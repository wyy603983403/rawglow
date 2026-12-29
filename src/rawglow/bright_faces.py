"""Decide whether a photo must be developed darker to keep a sunlit face.

darktable's default exposure can wash out a face that the camera kept: the RAW still
holds the skin colour, the developed picture no longer does, and no later step can
restore it. Where a face is close to white and clearly brighter than in the camera's
own JPEG, the photo is developed a second time with less exposure. Shadows that would
end up darker than in the camera JPEG get the missing part back from the look's
exposure lift, which leaves bright areas alone. All other photos keep their first
development. This is a camera match, not a quality approval.
"""
from __future__ import annotations

import math

import numpy as np

from .look import LUMA, _is_skin_hue, _median_hue_chroma, _smooth, _to_lab, srgb_decode

POLICY = "camera-jpeg-bright-face-redevelop-v1"
BRIGHT = (0.45, 0.60)  # linear luminance of a developed face: ordinary .. close to white
MAX_EV = 1.5
MIN_EV = 0.15
SIGMOID_CONTRAST = 1.5  # darktable 5.6.2 default tone curve, log-logistic
ASPECT_TOLERANCE = 0.03
MIN_FACE_SHARE = 0.5  # of the largest face's height; people far behind do not decide
MIN_EXCESS_SHARE = 0.0005
SHADOWS = (0.001, 0.1)  # linear luminance of the first development


def _linear(rgb):
    scale = np.float32(1 / 65535 if rgb.dtype == np.uint16 else 1 / 255)
    return srgb_decode(rgb.astype(np.float32) * scale)


def _core(rgb, face, shape):
    """Middle half of a face box given in ``shape`` pixels, read from ``rgb``."""
    sy, sx = rgb.shape[0] / shape[0], rgb.shape[1] / shape[1]
    x, y, w, h = (float(face[k]) for k in "xywh")
    x0, y0 = int(max(0, (x + .25 * w) * sx)), int(max(0, (y + .25 * h) * sy))
    return rgb[y0:int((y + .75 * h) * sy), x0:int((x + .75 * w) * sx)]


def exposure_excess(developed, camera):
    """Scene EV that moves display luminance ``developed`` to ``camera`` on the tone curve."""
    odds = [v / (1 - v) for v in (min(max(float(v), 1e-4), .995) for v in (developed, camera))]
    return math.log2(odds[0] / odds[1]) / SIGMOID_CONTRAST


def shadow_lift_ev(ours, theirs, reduce_ev):
    """Display EV that keeps shadows from falling below the camera picture's.

    In the shadows of the tone curve, one scene EV moves the picture by
    ``SIGMOID_CONTRAST`` EV. What the camera shows darker anyway is not lifted.
    """
    dark = (ours > SHADOWS[0]) & (ours < SHADOWS[1])
    if dark.mean() < .01:
        return 0.
    camera_ev = float(np.median(np.log2((theirs[dark] + SHADOWS[0]) / (ours[dark] + SHADOWS[0]))))
    lost = SIGMOID_CONTRAST * reduce_ev
    return min(max(camera_ev + lost, 0.), lost)


def median_luminance(developed):
    return float(np.median(_linear(developed[::4, ::4]) @ LUMA))


def plan(developed, camera, detect):
    """``developed``: uint16 sRGB, ``camera``: uint8 sRGB of the same framing.

    ``detect(developed)`` returns face boxes; it runs only if something is both bright
    and brighter than in the camera picture. Returns an audit with ``reduce_ev``.
    """
    import cv2

    result = {"policy": POLICY, "reduce_ev": 0.0, "quality_approved": False}
    height, width = developed.shape[:2]
    if abs(math.log((width / height) / (camera.shape[1] / camera.shape[0]))) > ASPECT_TOLERANCE:
        return {**result, "status": "camera_framing_differs"}
    size = (max(16, width // 16), max(16, height // 16))
    ours, theirs = (_linear(cv2.resize(p, size, interpolation=cv2.INTER_AREA)) @ LUMA
                    for p in (developed, camera))
    if ((ours > BRIGHT[0]) & (ours > 1.2 * theirs)).mean() < MIN_EXCESS_SHARE:
        return {**result, "status": "not_brighter_than_camera"}
    faces = list(detect(developed))
    if not faces:
        return {**result, "status": "no_face"}
    tallest = max(face["h"] for face in faces)
    records = []
    for face in faces:
        cores = [_core(picture, face, (height, width)) for picture in (developed, camera)]
        if face["h"] < MIN_FACE_SHARE * tallest or min(core.size for core in cores) < 3 * 64:
            continue
        linear = [_linear(core) for core in cores]
        before, reference = (float(np.median(core @ LUMA)) for core in linear)
        hue, chroma = _median_hue_chroma(_to_lab(linear[1]))
        excess = exposure_excess(before, reference)
        skin = chroma >= .02 and _is_skin_hue(hue)
        ev = min(MAX_EV, max(0., excess)) * float(_smooth(*BRIGHT, before)) if skin else 0.
        records.append({"box": [round(face[k]) for k in "xywh"], "developed": round(before, 4),
                        "camera": round(reference, 4), "excess_ev": round(excess, 3),
                        "camera_skin": bool(skin), "reduce_ev": round(ev, 3)})
    ev = max((record["reduce_ev"] for record in records), default=0.)
    result["faces"] = records
    if ev < MIN_EV:
        return {**result, "status": "faces_kept"}
    return {**result, "status": "develop_darker", "reduce_ev": ev,
            "shadow_lift_ev": round(shadow_lift_ev(ours, theirs, ev), 3)}
