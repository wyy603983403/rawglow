"""Explicit, byte-pinned CUDA x2 derivative; native CPU look stays unchanged.

The admitted graph is the K2 fixed2048 FP32 export of the official x2plus
checkpoint. Its exact bytes, geometry and padding are an algorithm identity;
unknown graphs, CPU execution, OOM retries and precision changes are rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from .colab_jobs import canonical_bytes, file_record

MODEL_NAME = "RealESRGAN_x2plus-fixed2048.onnx"
MODEL_SHA256 = "830caa8a419847d242df80f866a485f36c081934edf70290b63f7bc762fdf6c3"
MODEL_BYTES = 68918463
SOURCE_WEIGHT_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
FIXED_SIZE, TILE, OVERLAP, CONTEXT = 2048, 1536, 32, 256
CUDA, CPU = "CUDAExecutionProvider", "CPUExecutionProvider"
MIX_UNITS = 1_000_000
POLICY = "realesrgan-x2plus-cuda-fp32-fixed2048-v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _strength(value):
    _require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
             "upscale strength must be finite and between 0 and 1")
    amount = int((Decimal(str(value)) * MIX_UNITS).to_integral_value(rounding=ROUND_HALF_UP))
    return amount, amount / MIX_UNITS


def validate_options(scale, strength, *, backend):
    if scale is None:
        _require(strength is None, "--upscale-strength requires --upscale 2")
        return None
    _require(type(scale) is int and scale == 2 and backend == "cuda",
             "--upscale 2 requires --backend cuda")
    _, selected = _strength(0.5 if strength is None else strength)
    return {"scale": 2, "strength": selected}


def model_record(path):
    record = file_record(Path(path))
    _require(record["bytes"] == MODEL_BYTES and record["sha256"] == MODEL_SHA256,
             "the pinned Real-ESRGAN x2plus fixed2048 ONNX bytes are required")
    return {"name": "upscale_realesrgan_x2plus", "path": "models/" + MODEL_NAME,
            "bytes": record["bytes"], "sha256": record["sha256"],
            "source_weight_sha256": SOURCE_WEIGHT_SHA256,
            "runtime": "onnxruntime_cuda_fp32", "graph_precision": "FP32_by_exact_pinned_export",
            "external_weights": False}


def mix_rgb16(lanczos, gan, strength):
    """Quantised endpoints, encoded ICC domain, exact integer half-up mixing."""
    import numpy as np

    _require(isinstance(lanczos, np.ndarray) and isinstance(gan, np.ndarray) and
             lanczos.dtype == gan.dtype == np.uint16 and lanczos.shape == gan.shape,
             "matching uint16 endpoints required")
    amount, _ = _strength(strength)
    return ((lanczos.astype(np.uint64) * (MIX_UNITS - amount) +
             gan.astype(np.uint64) * amount + MIX_UNITS // 2) // MIX_UNITS).astype(np.uint16)


def _positions(length, tile, overlap):
    return [0] if length <= tile else list(range(0, length - overlap, tile - overlap))


def _feather(length, left, right):
    import numpy as np

    weight = np.ones(length, np.float32)
    for amount, reverse in ((left, False), (right, True)):
        if amount:
            ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(amount) + 0.5) / amount)).astype(np.float32)
            if reverse:
                weight[-amount:] *= ramp[::-1]
            else:
                weight[:amount] *= ramp
    return weight


def tiled_x2(rgb, forward, *, tile=TILE, overlap=OVERLAP, context=CONTEXT):
    """K2 cosine accumulation, retaining real context before fixed-graph padding."""
    import numpy as np

    _require(rgb.dtype == np.float32 and rgb.ndim == 3 and rgb.shape[2] == 3 and
             min(rgb.shape[:2]) >= 2 and all(n % 2 == 0 for n in rgb.shape[:2]) and
             np.isfinite(rgb).all(), "finite even-size float32 RGB input required")
    _require(all(type(n) is int and n >= 0 and n % 2 == 0 for n in (tile, overlap, context))
             and tile > overlap, "even explicit tile/context geometry required")
    height, width = rgb.shape[:2]
    ys, xs = _positions(height, tile, overlap), _positions(width, tile, overlap)
    total = np.zeros((height * 2, width * 2, 3), np.float32)
    weights = np.zeros((height * 2, width * 2), np.float32)
    seams_x, seams_y = [], []
    started = time.monotonic()
    for yi, y in enumerate(ys):
        ey = min(y + tile, height)
        top = max(0, min(ys[yi - 1] + tile, height) - y) if yi else 0
        bottom = ey - ys[yi + 1] if yi + 1 < len(ys) else 0
        wy = _feather((ey - y) * 2, top * 2, bottom * 2)
        if yi + 1 < len(ys):
            seams_y.append(ey * 2 - bottom)
        for xi, x in enumerate(xs):
            ex = min(x + tile, width)
            left = max(0, min(xs[xi - 1] + tile, width) - x) if xi else 0
            right = ex - xs[xi + 1] if xi + 1 < len(xs) else 0
            wx = _feather((ex - x) * 2, left * 2, right * 2)
            if yi == 0 and xi + 1 < len(xs):
                seams_x.append(ex * 2 - right)
            y0, y1 = max(0, y - context), min(height, ey + context)
            x0, x1 = max(0, x - context), min(width, ex + context)
            prediction = forward(rgb[y0:y1, x0:x1])
            _require(prediction.dtype == np.float32 and
                     prediction.shape == ((y1 - y0) * 2, (x1 - x0) * 2, 3) and
                     np.isfinite(prediction).all(), "invalid x2 model output")
            core = prediction[(y - y0) * 2:(ey - y0) * 2, (x - x0) * 2:(ex - x0) * 2]
            weight = wy[:, None] * wx[None, :]
            total[y * 2:ey * 2, x * 2:ex * 2] += core * weight[:, :, None]
            weights[y * 2:ey * 2, x * 2:ex * 2] += weight
    _require(np.isfinite(total).all() and np.isfinite(weights).all() and weights.min() > 0,
             "nonfinite or uncovered x2 output")
    total /= weights[:, :, None]
    return total, {"tile": tile, "overlap": overlap, "context": context,
                   "tile_calls": len(xs) * len(ys), "wall_seconds": time.monotonic() - started,
                   "seams_x_output": sorted(set(seams_x)), "seams_y_output": sorted(set(seams_y))}


def _reject_constant(value):
    raise ValueError("nonfinite profile JSON constant: " + value)


def profile_evidence(path):
    """Admit only actual CUDA execution, plus explicitly identified ORT fences."""
    from .model_lane import node_placement

    before = file_record(Path(path))
    _require(before["bytes"] <= 128 * 1024**2, "SR profile exceeds the explicit evidence limit")
    events = json.loads(Path(path).read_bytes(), parse_constant=_reject_constant)
    _require(type(events) is list, "ORT profile must be a JSON event list")
    executed = []
    for event in events:
        _require(type(event) is dict and
                 (event.get("args") is None or type(event["args"]) is dict), "invalid ORT event")
        name, args = event.get("name", ""), event.get("args") or {}
        _require(type(name) is str, "invalid ORT event name")
        if event.get("cat") != "Node":
            _require(not name.endswith("_kernel_time"), "kernel outside Node category")
            continue
        if name.endswith(("_fence_before", "_fence_after")):
            continue
        _require(args.get("provider") == CUDA and type(args.get("op_name")) is str,
                 "SR profile contains CPU or unknown execution")
        executed.append(event)
    placement = node_placement(executed)
    _require(bool(executed) and placement["heavy_ops_by_provider"].get(CUDA, {}).get("Conv", 0) > 0,
             "SR profile does not prove actual CUDA convolution")
    _require(before == file_record(Path(path)), "SR profile changed during validation")
    return {"profile": before, "placement": placement, "execution_events": len(executed),
            "CPU_execution_events": 0, "unknown_execution_events": 0,
            "all_execution_events_proven_allowed": True}


class Upscaler:
    def __init__(self, *, model, device_id, threads, strength):
        from . import gpu_devices, look_cuda

        _require(type(threads) is int and threads >= 1 and type(device_id) is int and device_id >= 0,
                 "positive CPU thread budget and nonnegative CUDA ordinal required")
        self.model, self.device_id, self.threads = Path(model), device_id, threads
        self.model_record = model_record(self.model)
        self.amount, self.strength = _strength(strength)
        self.ort = look_cuda._runtime()
        _require(platform.python_implementation() == "CPython" and platform.python_version_tuple()[:2] == ("3", "12")
                 and self.ort.__version__ == "1.31.0", "SR requires isolated CPython3.12 / ORT-GPU1.31.0")
        _require(CUDA in self.ort.get_available_providers(), "CUDA provider unavailable")
        self.gpu = gpu_devices.cuda_device(device_id)
        self.visibility = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
        self.requested = {"device_id": str(device_id), "use_tf32": "0", "do_copy_in_default_stream": "1",
                          "cudnn_conv_algo_search": "HEURISTIC", "gpu_mem_limit": str(14700 * 1024**2),
                          "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "1",
                          "prefer_nhwc": "0"}
        self.record = {"policy": POLICY, "scale": 2, "strength": self.strength,
                       "strength_millionths": self.amount, "model": self.model_record,
                       "backend": "cuda", "gpu": self.gpu, "device_environment": self.visibility,
                       "runtime": {"python": platform.python_version(), "onnxruntime_gpu": self.ort.__version__},
                       "precision": "fp32_graph_and_IO", "runtime_precision_verified": False,
                       "fixed_input_shape": [1, 3, FIXED_SIZE, FIXED_SIZE],
                       "tile": TILE, "overlap": OVERLAP, "context": CONTEXT,
                       "padding": "reflect_bottom_right_to_fixed2048", "feather": "cosine_pixel_centres_float32",
                       "mix": "quantised_RGB16_original_sRGB_encoded_half_up_millionths",
                       "lanczos": "OpenCV_INTER_LANCZOS4_uint16", "provider_options": self.requested,
                       "cpu_threads": threads, "artifact_contract": "native_plus_x2_and_CUDA_profile_v2"}
        self._frozen_record = canonical_bytes(self.record)

    def recheck(self):
        from . import gpu_devices, look_cuda

        _require(canonical_bytes(self.record) == self._frozen_record and
                 self.strength == self.record["strength"] and self.amount == self.record["strength_millionths"] and
                 self.threads == self.record["cpu_threads"] and model_record(self.model) == self.model_record and
                 gpu_devices.cuda_device(self.device_id) == self.gpu and
                 all(os.environ.get(k) == v for k, v in self.visibility.items()) and
                 look_cuda._runtime().__version__ == self.record["runtime"]["onnxruntime_gpu"],
                 "SR model, runtime or CUDA device changed during batch")

    def _settings(self, session):
        ort, options = self.ort, session.get_session_options()
        actual = session.get_provider_options()
        _require(session.get_providers() in ([CUDA], [CUDA, CPU]) and
                 options.get_session_config_entry("session.disable_cpu_ep_fallback") == "1" and
                 options.intra_op_num_threads == self.threads and options.inter_op_num_threads == 1 and
                 options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL and options.enable_profiling and
                 all(str(actual.get(CUDA, {}).get(k)) == v for k, v in self.requested.items()),
                 "SR session permits fallback, wrong precision settings or device drift")
        return canonical_bytes({"providers": session.get_providers(), "options": actual})

    def process(self, rgb16, destination, icc, *, source_master, metadata_tool):
        import cv2
        import numpy as np
        import tifffile

        from .model_lane import admit_srgb_input
        from .upscale_metadata import carry_upscaled_metadata

        self.recheck()
        _require(isinstance(rgb16, np.ndarray) and rgb16.dtype == np.uint16 and rgb16.ndim == 3 and
                 rgb16.shape[2] == 3, "SR takes the completed RGB16 look master")
        certificate = admit_srgb_input(icc)
        destination = Path(destination)
        profile_path = destination.with_name("image-x2-profile.json")
        _require(not destination.exists() and not destination.is_symlink() and
                 not profile_path.exists() and not profile_path.is_symlink(), "fresh SR output paths required")
        payload = self.model.read_bytes()
        _require(len(payload) == MODEL_BYTES and hashlib.sha256(payload).hexdigest() == MODEL_SHA256,
                 "SR model bytes changed before session creation")
        options = self.ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = self.threads, 1
        options.execution_mode = self.ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_profiling = True
        options.profile_file_prefix = str(destination.parent / "image-x2-trace")
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        started = time.monotonic()
        session = self.ort.InferenceSession(payload, sess_options=options, providers=[(CUDA, self.requested)],
                                            enable_fallback=False, read_config_from_model=False)
        del payload
        session.disable_fallback()
        initialized = time.monotonic()
        try:
            settings = self._settings(session)
            inputs, outputs = session.get_inputs(), session.get_outputs()
            _require(len(inputs) == len(outputs) == 1 and inputs[0].type == outputs[0].type == "tensor(float)" and
                     inputs[0].shape == [1, 3, FIXED_SIZE, FIXED_SIZE] and
                     outputs[0].shape == [1, 3, FIXED_SIZE * 2, FIXED_SIZE * 2], "SR graph I/O differs from fixed export")

            def forward(pixels):
                _require(self._settings(session) == settings, "SR session settings changed")
                h, w = pixels.shape[:2]
                _require(h % 2 == w % 2 == 0 and h <= FIXED_SIZE and w <= FIXED_SIZE,
                         "SR patch exceeds fixed shape or has odd dimensions")
                padded = np.pad(pixels, ((0, FIXED_SIZE - h), (0, FIXED_SIZE - w), (0, 0)), mode="reflect")
                tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
                values = session.run([outputs[0].name], {inputs[0].name: tensor})
                _require(len(values) == 1 and isinstance(values[0], np.ndarray) and values[0].dtype == np.float32 and
                         values[0].shape == (1, 3, FIXED_SIZE * 2, FIXED_SIZE * 2) and np.isfinite(values[0]).all(),
                         "SR returned non-FP32, nonfinite or wrong-size output")
                return np.ascontiguousarray(values[0][0, :, :h * 2, :w * 2].transpose(1, 2, 0))

            full_started = time.monotonic()
            raw_float, tiling = tiled_x2(rgb16.astype(np.float32) / np.float32(65535), forward)
            raw = np.rint(np.clip(raw_float, 0, 1) * np.float32(65535)).astype(np.uint16)
            del raw_float
            cv2.setNumThreads(self.threads)
            height, width = rgb16.shape[:2]
            lanczos = cv2.resize(rgb16, (width * 2, height * 2), interpolation=cv2.INTER_LANCZOS4)
            mixed = np.empty_like(raw)
            for row in range(0, mixed.shape[0], 128):
                mixed[row:row + 128] = mix_rgb16(lanczos[row:row + 128], raw[row:row + 128], self.strength)
            del raw, lanczos
            with destination.open("xb") as stream:
                tifffile.imwrite(stream, mixed, photometric="rgb", planarconfig="contig", iccprofile=icc, metadata=None)
            with tifffile.TiffFile(destination) as image:
                page = image.pages[0]
                _require(len(image.pages) == 1 and page.dtype == np.uint16 and page.photometric == 2 and
                         page.planarconfig == 1 and bytes(page.tags[34675].value) == icc and
                         np.array_equal(page.asarray(), mixed), "SR TIFF pixels/ICC did not read back")
            file_record(destination)  # Include the same streaming checksum work as K2's timed writer.
            full_seconds = time.monotonic() - full_started
            del mixed
            _require(self._settings(session) == settings, "SR session changed during inference")
        finally:
            try:
                trace = Path(session.end_profiling())
                _require(trace.resolve().parent == destination.parent.resolve() and not trace.is_symlink(),
                         "private SR profile required")
                with trace.open("rb") as source, profile_path.open("xb") as target:
                    shutil.copyfileobj(source, target)
            finally:
                session = None
        evidence = profile_evidence(profile_path)
        metadata = carry_upscaled_metadata(metadata_tool, Path(source_master), destination, icc)
        self.recheck()
        return {"scale": 2, "strength": self.strength, "shape": [height * 2, width * 2, 3], "dtype": "uint16",
                "icc_sha256": hashlib.sha256(icc).hexdigest(), "input_encoding": certificate,
                "output": file_record(destination), "profile": evidence["profile"],
                "execution": {"backend": "cuda", "device_id": self.device_id, "gpu": self.gpu,
                              **{k: v for k, v in evidence.items() if k != "profile"},
                              "actual_settings": json.loads(settings), "runtime_precision_verified": False},
                "tiling": tiling, "metadata": metadata,
                "timing": {"initialization_seconds": initialized - started, "mixed_TIFF_write_readback_seconds": full_seconds,
                           "with_metadata_profile_seconds": time.monotonic() - started},
                "quality_approved": False}


def prepare(*, model, device_id, threads, strength=0.5):
    return Upscaler(model=model, device_id=device_id, threads=threads, strength=strength)
