"""Face boxes for the finishing look, via the existing pinned YuNet entry point.

Detection only decides *where* the look may brighten a backlit face; it never
retouches, reshapes or restores faces. Inference is the project's existing
``ops.detect_face_regions`` (pinned SHA-256, area-resized 1600/2400 long-edge
passes plus horizontal flips, every row kept). A backlit face is exactly what
the look needs to find, so the same passes are repeated on a display-gamma
brightened copy. A face is kept when at least ``min_passes`` of the eight
passes agree (IoU >= 0.5); its box is the per-pass median. Lone detections are
dropped, so a single spurious hit cannot brighten a random region. No
detection is not proof that no face exists.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


def _ops():
    from rawglow.ops import detect_face_regions
    return detect_face_regions


def model_record(path) -> dict:
    """Verify the YuNet file against the pinned hash; this record enters the job recipe."""
    import hashlib
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("YuNet model must be a regular file")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != _ops().MODEL_SHA256:
        raise ValueError("YuNet model SHA-256 does not match the pinned upstream file")
    return {"name": YUNET_NAME, "sha256": digest, "source": YUNET_URL,
            "score_threshold": _ops().SCORE_THRESHOLD, "passes": "1600/2400 x flip x (as-is, gamma)"}


def _iou(a, b) -> float:
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter else 0.0


def consensus(passes: dict, frame_shape, *, min_passes: int = 2) -> list[dict]:
    """Group boxes across passes by IoU >= 0.5; keep groups seen in >= min_passes passes."""
    height, width = frame_shape
    groups: list[dict] = []
    for name in sorted(passes):
        for box, score in passes[name]:
            for group in groups:
                if name not in group["passes"] and _iou(box, group["anchor"]) >= 0.5:
                    group["passes"][name] = (box, score)
                    break
            else:
                groups.append({"anchor": box, "passes": {name: (box, score)}})
    faces = []
    for group in groups:
        if len(group["passes"]) < min_passes:
            continue
        boxes = np.array([b for b, _ in group["passes"].values()], dtype=np.float64)
        x, y, w, h = (float(v) for v in np.median(boxes, axis=0))  # plain floats for JSON
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(width), x + w), min(float(height), y + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        faces.append({"x": round(x0, 1), "y": round(y0, 1), "w": round(x1 - x0, 1),
                      "h": round(y1 - y0, 1), "passes": len(group["passes"]),
                      "score": round(float(max(s for _, s in group["passes"].values())), 4)})
    return sorted(faces, key=lambda f: (f["y"], f["x"]))


def detect_faces(pixels16, model_path, *, min_passes: int = 2,
                 long_edges=(1600, 2400)) -> list[dict]:
    """``pixels16``: native uint16 encoded sRGB HxWx3. Returns consensus face boxes."""
    pixels16 = np.asarray(pixels16)
    if pixels16.dtype != np.uint16 or pixels16.ndim != 3 or pixels16.shape[2] != 3:
        raise ValueError("native uint16 RGB required")
    model_record(model_path)
    ops = _ops()
    detector = ops.load_detector(model_path)
    passes = {}
    gamma = np.clip(np.power(pixels16.astype(np.float32) / 65535, 1 / 2.2) * 65535, 0, 65535)
    for label, frame in (("as-is", pixels16), ("gamma", gamma.astype(np.uint16))):
        _, detail = ops.infer_face_passes(frame, detector, long_edges=tuple(long_edges))
        for name, record in detail.items():
            passes[f"{label}-{name}"] = [(box["xywh"], box["score"]) for box in record["boxes"]]
    model_record(model_path)
    return consensus(passes, pixels16.shape[:2], min_passes=min_passes)
