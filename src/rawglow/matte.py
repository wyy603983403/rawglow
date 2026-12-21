"""Person matte for the look's fill light, from MODNet run by onnxruntime on the CPU.

The matte only restricts *where* the fill light may act, so a backlit person is
brightened without lifting the background behind them. It never cuts out,
blurs or replaces anything.

Model: MODNet photographic portrait matting (Apache-2.0,
https://github.com/ZHKKKe/MODNet), the ONNX export the authors publish as
``modnet_photographic_portrait_matting.onnx`` (official link is Google Drive).
The pinned SHA-256 is the byte-identical file mirrored by several independent
Hugging Face repositories (e.g. DavG25/modnet-pretrained-models, gradio/Modnet,
liuyulvv/MODNet); the Drive original itself could not be fetched here.
OpenCV 4.14's ONNX importer (the version in the hash locks) cannot load this
graph, so the look lane carries onnxruntime in its own lock
(``colab-look-cp3XY.lock``); the model-free native lock stays without it.
Preprocessing follows the authors' inference script: RGB scaled to [-1, 1],
short side 512, both sides multiples of 32, area resize.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODNET_NAME = "modnet_photographic_portrait_matting.onnx"
MODNET_SHA256 = "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"
MODNET_SOURCES = (
    "https://github.com/ZHKKKe/MODNet",
    ("https://huggingface.co/DavG25/modnet-pretrained-models/resolve/main/models/"
     "modnet_photographic_portrait_matting.onnx"),
)
REF_SIZE = 512


def model_record(path) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("MODNet model must be a regular file")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MODNET_SHA256:
        raise ValueError("MODNet model SHA-256 does not match the pinned published export")
    import onnxruntime

    return {"name": MODNET_NAME, "sha256": digest, "sources": list(MODNET_SOURCES),
            "runtime": f"onnxruntime_cpu_{onnxruntime.__version__}", "ref_size": REF_SIZE}


def model_input_size(height: int, width: int, ref: int = REF_SIZE) -> tuple[int, int]:
    """(h, w) exactly as the authors' inference script computes it, then floored to /32."""
    if min(height, width) < 32:
        raise ValueError("image too small for matting")
    if max(height, width) < ref or min(height, width) > ref:
        if width >= height:
            rh, rw = ref, int(width / height * ref)
        else:
            rh, rw = int(height / width * ref), ref
    else:
        rh, rw = height, width
    return rh - rh % 32, rw - rw % 32


def _session(model_path, threads):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    return onnxruntime.InferenceSession(str(model_path), sess_options=options,
                                        providers=["CPUExecutionProvider"])


def person_matte(rgb8, model_path, *, session=None, threads: int = 4) -> np.ndarray:
    """``rgb8``: encoded sRGB uint8 HxWx3 (any size). Returns float32 matte at model size."""
    import cv2

    rgb8 = np.asarray(rgb8)
    if rgb8.ndim != 3 or rgb8.shape[2] != 3 or rgb8.dtype != np.uint8:
        raise ValueError("8-bit RGB image required")
    if session is None:
        model_record(model_path)
        session = _session(model_path, threads)
    rh, rw = model_input_size(*rgb8.shape[:2])
    x = cv2.resize(rgb8, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    feed = {session.get_inputs()[0].name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
    out = np.asarray(session.run(None, feed)[0], dtype=np.float32)
    if out.shape != (1, 1, rh, rw) or not np.isfinite(out).all():
        raise ValueError("unexpected MODNet output")
    if model_path is not None:
        model_record(model_path)  # the file must not change while it is used
    return np.clip(out[0, 0], 0, 1)
