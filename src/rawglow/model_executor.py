"""Explicit whole-frame or tiled research inference with byte-bound model evidence.

This is not a production/Colab adapter or an image writer. It never downloads,
resizes, clips, retries or silently changes device/precision, and it tiles only
through ``run_candidate_tiled`` with the recipe's explicit tile/overlap. Callers
must enforce any process memory limit; the thread budget is not a memory boundary.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import tempfile
import time
from pathlib import Path

from .colab_jobs import canonical_bytes
from .execution_policy import plan_execution
from .model_lane import (
    EXPECTED_PROVIDER,
    LANE_SPECS,
    admit_srgb_input,
    execution_record,
    lane_recipe,
    require_device,
    session_options,
)
from .onnx_precision import audit_onnx_fp32

_POLICY = "whole-frame-fp32-v1"
_TILED_POLICY = "tiled-context-fp32-v1"
_LAYOUT = "NCHW"


class CandidateExecutionError(RuntimeError):
    """The explicit research attempt failed; no completed output is certified."""


def _require_runtime_version(ort) -> None:
    version = getattr(ort, "__version__", None)
    if type(version) is not str or not re.fullmatch(r"[1-9][0-9]*\.[0-9]+\.[0-9]+", version):
        raise CandidateExecutionError("a reviewed stable ONNX Runtime version is required")
    parts = tuple(int(value) for value in version.split("."))
    if parts < (1, 23, 2) or parts[0] != 1:
        raise CandidateExecutionError("this executor requires stable ONNX Runtime >=1.23.2,<2")


def _recipe_snapshot(bundle, tiled: bool = False) -> dict:
    try:
        snapshot = json.loads(canonical_bytes(bundle))
        if type(snapshot) is not dict or set(snapshot) != {"recipe", "recipe_sha256"}:
            raise ValueError
        recipe = snapshot["recipe"]
        if type(recipe) is not dict:
            raise ValueError
        if hashlib.sha256(canonical_bytes(recipe)).hexdigest() != snapshot["recipe_sha256"]:
            raise CandidateExecutionError("recipe content does not match its SHA256")
        if not tiled and (recipe.get("tile") is not None or recipe.get("overlap") != 0):
            raise CandidateExecutionError("whole-frame execution requires tile=None and overlap=0")
        if tiled and (type(recipe.get("tile")) is not int or type(recipe.get("overlap")) is not int
                      or recipe["overlap"] < 1):
            raise CandidateExecutionError("tiled execution requires an int tile and context overlap >= 1")
        candidate = recipe["candidate"]
        if type(candidate) is not dict or candidate.get("name") not in LANE_SPECS:
            raise ValueError
        if candidate.get("precision") != "fp32":
            raise ValueError
        if any(candidate.get(key) != value
               for key, value in LANE_SPECS[candidate["name"]].items()):
            raise ValueError
        rebuilt = lane_recipe(candidate, tile=recipe["tile"], overlap=recipe["overlap"],
                              strength=recipe["strength"])
        if canonical_bytes(rebuilt) != canonical_bytes(snapshot):
            raise ValueError
        weight = candidate["weight"]
        if (type(weight) is not dict or type(weight.get("sha256")) is not str
                or not re.fullmatch("[0-9a-f]{64}", weight["sha256"])
                or type(weight.get("bytes")) is not int or weight["bytes"] < 1
                or type(candidate.get("graph_precision")) is not dict):
            raise ValueError
        return snapshot
    except CandidateExecutionError:
        raise
    except (KeyError, TypeError, ValueError):
        raise CandidateExecutionError("invalid or unsupported frozen lane recipe") from None


def _model_snapshot(weight_path: Path, candidate: dict) -> tuple[bytes, dict]:
    try:
        path = Path(weight_path)
        if path.is_symlink() or not path.is_file():
            raise CandidateExecutionError("ordinary model weight file required")
        payload = path.read_bytes()
    except CandidateExecutionError:
        raise
    except (OSError, TypeError, ValueError):
        raise CandidateExecutionError("model weight file could not be read") from None
    expected = candidate["weight"]
    if (len(payload) != expected["bytes"]
            or hashlib.sha256(payload).hexdigest() != expected["sha256"]):
        raise CandidateExecutionError("model bytes differ from the frozen weight evidence")
    try:
        certificate = audit_onnx_fp32(payload, expected_sha256=expected["sha256"])
    except ValueError:
        raise CandidateExecutionError("model graph precision audit failed") from None
    if canonical_bytes(certificate) != canonical_bytes(candidate["graph_precision"]):
        raise CandidateExecutionError("model graph certificate changed; repeat candidate admission")
    if certificate["input_types"] != ["FLOAT"] or certificate["output_types"] != ["FLOAT"]:
        raise CandidateExecutionError("one actual FLOAT image input and output are required")
    return payload, certificate


def _tile_windows(height: int, width: int, tile: int, overlap: int) -> list:
    """Core boxes partition the frame; windows add context, clipped to the frame.

    Windows are never padded with synthetic pixels, so each window sees the same
    frame boundary as a whole-frame run. Boxes are (top, left, bottom, right).
    """
    core = tile - 2 * overlap
    if core < 1:
        raise CandidateExecutionError("tile must leave a positive core after context")
    windows = []
    for top in range(0, height, core):
        for left in range(0, width, core):
            box = (top, left, min(top + core, height), min(left + core, width))
            window = (max(box[0] - overlap, 0), max(box[1] - overlap, 0),
                      min(box[2] + overlap, height), min(box[3] + overlap, width))
            windows.append((box, window))
    return windows


def _image_snapshot(np, rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.dtype("float32")
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        raise CandidateExecutionError("nonempty HxWx3 float32 RGB input required")
    image = np.array(rgb, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 1):
        raise CandidateExecutionError("input RGB must be finite and normalized to [0, 1]")
    return image


def _image_record(image) -> dict:
    return {"shape": list(image.shape), "dtype": "float32",
            "pixel_sha256": hashlib.sha256(memoryview(image).cast("B")).hexdigest()}


def _validate_interface(values, expected_shape: tuple[int, ...], direction: str) -> str:
    if len(values) != 1:
        raise CandidateExecutionError(f"one model {direction} is required")
    value = values[0]
    if value.type != "tensor(float)" or not isinstance(value.shape, (list, tuple)):
        raise CandidateExecutionError(f"FLOAT NCHW model {direction} is required")
    if len(value.shape) != 4:
        raise CandidateExecutionError(f"rank-four NCHW model {direction} is required")
    if type(value.shape[1]) is not int or value.shape[1] != 3:
        raise CandidateExecutionError(f"model {direction} requires an explicit NCHW channel axis of 3")
    for actual, expected in zip(value.shape, expected_shape):
        if type(actual) is int:
            if actual != expected:
                raise CandidateExecutionError(f"model {direction} dimensions differ from native RGB")
        elif actual is not None and (type(actual) is not str or not actual):
            raise CandidateExecutionError(f"unsupported model {direction} dimension")
    if type(value.name) is not str or not value.name:
        raise CandidateExecutionError(f"model {direction} name is missing")
    return value.name


def _validate_output(np, outputs, shape):
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
        raise CandidateExecutionError("one actual model output is required")
    output = outputs[0]
    if (not isinstance(output, np.ndarray) or output.dtype != np.dtype("float32")
            or output.shape != shape):
        raise CandidateExecutionError("actual output must preserve native NCHW shape and float32")
    if not np.isfinite(output).all() or np.any(output < 0) or np.any(output > 1):
        raise CandidateExecutionError("actual model output must be finite and in [0, 1]; no clipping")
    return np.ascontiguousarray(output[0].transpose(1, 2, 0))


def _read_profile(path, directory: Path) -> tuple[list[dict], str]:
    try:
        path = Path(path)
        if path.is_symlink() or path.resolve().parent != directory.resolve() or not path.is_file():
            raise ValueError
        payload = path.read_bytes()
        events = json.loads(payload)
        if type(events) is not list or any(
                type(event) is not dict
                or (event.get("args") is not None and type(event["args"]) is not dict)
                for event in events):
            raise ValueError
        return events, hashlib.sha256(payload).hexdigest()
    except (OSError, TypeError, ValueError):
        raise CandidateExecutionError("valid private ORT profiling evidence required") from None


def _run_candidate_whole_frame(recipe_bundle, *, weight_path: Path, rgb,
                              icc_profile: bytes, backend: str = "cpu",
                              cpu_budget: int, device_id: int = 0, tiled: bool = False):
    """Return native float32 RGB and evidence only after one proven inference.

    The caller supplies already-decoded RGB and its actual ICC; this function
    cannot establish their provenance from a source file. Profile artifacts are
    temporary and removed, including on failures. No output image is exported.
    CPU threads are bounded, but process memory is not hard-limited here.
    """
    started = time.perf_counter()
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        raise CandidateExecutionError("NumPy and ONNX Runtime are required") from None

    # Older releases can silently ignore enable_fallback=False in the constructor.
    # This is a conservative supported baseline, not a claim about its first release.
    _require_runtime_version(ort)
    snapshot = _recipe_snapshot(recipe_bundle, tiled)
    recipe = snapshot["recipe"]
    candidate = recipe["candidate"]
    image = _image_snapshot(np, rgb)
    if type(icc_profile) is not bytes:
        raise CandidateExecutionError("actual input ICC bytes are required")
    try:
        icc = admit_srgb_input(icc_profile)
        providers, requested_options = session_options(backend, "fp32", device_id=device_id)
        plan = plan_execution(width=image.shape[1], height=image.shape[0],
                              cpu_budget=cpu_budget, backend=backend,
                              available_providers=tuple(ort.get_available_providers()))
    except (ValueError, RuntimeError):
        raise CandidateExecutionError("input ICC, device or allocated CPU budget is invalid/unavailable") from None
    alpha = np.float32(recipe["strength"])
    if not np.isfinite(alpha) or alpha <= 0 or alpha > 1:
        raise CandidateExecutionError("strength cannot be represented as a positive float32 fraction")
    payload, graph = _model_snapshot(weight_path, candidate)
    input_record = {**_image_record(image), "icc_certificate": icc,
                    "scope": "caller_supplied_rgb_and_icc"}
    height, width = image.shape[:2]
    if tiled:
        windows = _tile_windows(height, width, recipe["tile"], recipe["overlap"])
    else:
        windows = [((0, 0, height, width), (0, 0, height, width))]
    policy = _TILED_POLICY if tiled else _POLICY
    tiling = {"tile": recipe["tile"], "overlap": recipe["overlap"], "windows": len(windows),
              "padding": "none_clipped_to_frame", "stitching": "core_copy"}
    first = windows[0][1]
    shape = (1, 3, first[2] - first[0], first[3] - first[1])
    # Whole-frame keeps its input allocated before any runtime session exists.
    whole_tensor = None if tiled else np.array(
        image.transpose(2, 0, 1)[None], dtype=np.float32, order="C", copy=True)
    validation_finished = time.perf_counter()
    settings = {"execution_mode": "ORT_SEQUENTIAL", "graph_optimization": "ORT_DISABLE_ALL",
                "intra_op_threads": plan.intra_op_threads, "inter_op_threads": 1,
                "cpu_budget": cpu_budget, "device_id": device_id,
                "python_provider_fallback": False, "cpu_ep_fallback_disabled": backend == "cuda",
                "read_config_from_model": False, "hard_memory_limit_enforced": False}
    session = None
    try:
        with tempfile.TemporaryDirectory(prefix="rawglow-model-profile-") as temporary:
            directory = Path(temporary)
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = str(directory / "inference")
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.intra_op_num_threads = plan.intra_op_threads
            options.inter_op_num_threads = 1
            if backend == "cuda":
                options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            profile_path = None
            try:
                session = ort.InferenceSession(
                    payload, sess_options=options, providers=providers,
                    enable_fallback=False, read_config_from_model=False)
                session.disable_fallback()
                actual_session = session.get_session_options()
                if (actual_session.intra_op_num_threads != plan.intra_op_threads
                        or actual_session.inter_op_num_threads != 1
                        or actual_session.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
                        or actual_session.graph_optimization_level
                        != ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                        or not actual_session.enable_profiling):
                    raise CandidateExecutionError("actual ORT session settings differ from the request")
                if (backend == "cuda"
                        and actual_session.get_session_config_entry("session.disable_cpu_ep_fallback") != "1"):
                    raise CandidateExecutionError("actual CUDA session allows CPU fallback")
                settings["intra_op_threads"] = actual_session.intra_op_num_threads
                settings["inter_op_threads"] = actual_session.inter_op_num_threads
                settings["session_options_verified"] = True
                actual_providers = list(session.get_providers())
                actual_options = json.loads(canonical_bytes(session.get_provider_options()))
                # ORT can register its default CPU EP without assigning it nodes.
                # The disabled-fallback setting and profile enforce CUDA execution.
                allowed_registered = [[EXPECTED_PROVIDER[backend]]]
                if backend == "cuda":
                    allowed_registered.append([EXPECTED_PROVIDER["cuda"], EXPECTED_PROVIDER["cpu"]])
                if actual_providers not in allowed_registered:
                    raise CandidateExecutionError("actual session providers differ from the requested device")
                if backend == "cuda":
                    actual_cuda = actual_options.get("CUDAExecutionProvider") or {}
                    if any(str(actual_cuda.get(key)) != value
                           for key, value in requested_options.items()):
                        raise CandidateExecutionError("actual CUDA device or FP32 options differ from request")
                inputs, outputs_meta = session.get_inputs(), session.get_outputs()
                input_name = _validate_interface(inputs, shape, "input")
                output_name = _validate_interface(outputs_meta, shape, "output")
                if tiled and any(type(dim) is int for value in (*inputs, *outputs_meta)
                                 for dim in value.shape[2:]):
                    raise CandidateExecutionError("tiled execution requires dynamic spatial dimensions")
                session_finished = time.perf_counter()
                output = np.empty_like(image)
                for (core_top, core_left, core_bottom, core_right), window in windows:
                    top, left, bottom, right = window
                    window_shape = (1, 3, bottom - top, right - left)
                    tensor = whole_tensor if whole_tensor is not None else np.array(
                        image[top:bottom, left:right].transpose(2, 0, 1)[None],
                        dtype=np.float32, order="C", copy=True)
                    part = _validate_output(
                        np, session.run([output_name], {input_name: tensor}), window_shape)
                    output[core_top:core_bottom, core_left:core_right] = part[
                        core_top - top:core_bottom - top, core_left - left:core_right - left]
                    del tensor, part
                whole_tensor = None
                inference_finished = time.perf_counter()
                if (session.get_providers() != actual_providers
                        or canonical_bytes(session.get_provider_options())
                        != canonical_bytes(actual_options)):
                    raise CandidateExecutionError("actual providers or options changed during inference")
            finally:
                if session is not None:
                    try:
                        profile_path = session.end_profiling()
                    except Exception:  # noqa: BLE001 - never certify an unfinished trace.
                        raise CandidateExecutionError("ORT profiling finalization failed") from None
                    finally:
                        # Release ORT while its private directory still exists.
                        session = None
            events, profile_sha = _read_profile(profile_path, directory)
            runtime = {"onnxruntime": ort.__version__, "numpy": np.__version__,
                       "python": platform.python_version(), "platform": platform.platform(),
                       "machine": platform.machine()}
            execution = execution_record(
                backend, session_providers=actual_providers, requested_options=requested_options,
                actual_options=actual_options, profile_events=events, runtime=runtime)
            require_device(execution)
            if any(provider != EXPECTED_PROVIDER[backend]
                   for provider in execution["placement"]["nodes_by_provider"]):
                raise CandidateExecutionError("profile contains nodes executed on another device")
            execution.update(policy=policy, layout=_LAYOUT, tiling=tiling,
                             session_settings=settings, profile_sha256=profile_sha,
                             runtime_precision_verified=False)
            if alpha != np.float32(1.0):
                output = np.add(np.multiply(image, np.float32(1.0) - alpha),
                                np.multiply(output, alpha), dtype=np.float32)
            if not np.isfinite(output).all() or np.any(output < 0) or np.any(output > 1):
                raise CandidateExecutionError("blended output must be finite and in [0, 1]; no clipping")
            output = np.ascontiguousarray(output)
            output_record = _image_record(output)
            strength = {"requested": recipe["strength"], "applied_float32": float(alpha)}
            identity = {"recipe_sha256": snapshot["recipe_sha256"], "input": input_record,
                        "output": output_record, "strength": strength,
                        "execution": {"policy": policy, "layout": _LAYOUT, "tiling": tiling,
                                      "backend": backend, "requested_options": requested_options,
                                      "actual_options": actual_options, "runtime": runtime,
                                      "session_settings": settings}}
            evidence = {"schema_version": 1,
                        "scope": "opt_in_tiled_research" if tiled else "opt_in_whole_frame_research",
                        "recipe_sha256": snapshot["recipe_sha256"],
                        "candidate_name": candidate["name"],
                        "weight": {"sha256": graph["weight_sha256"], "bytes": len(payload)},
                        "graph_precision": graph, "input": input_record, "output": output_record,
                        "execution": execution, "strength": strength,
                        "timings_seconds": {
                            "validation": validation_finished - started,
                            "session_creation": session_finished - validation_finished,
                            "inference": inference_finished - session_finished,
                            "total": time.perf_counter() - started},
                        "run_identity": hashlib.sha256(canonical_bytes(identity)).hexdigest(),
                        "runtime_precision_verified": False, "quality_approved": False,
                        "tiff_exported": False, "completion_manifest": False}
            # Reject non-JSON/non-finite runtime evidence before returning an output.
            canonical_bytes(evidence)
            return output, evidence
    except CandidateExecutionError:
        raise
    except Exception:  # noqa: BLE001 - sanitize runtime errors and fail closed.
        # No exception-triggered second inference, precision/tile change or fallback.
        raise CandidateExecutionError("whole-frame inference or execution evidence failed; no retry") from None
    finally:
        # Drop the session before leaving the call; only metadata and RGB are returned.
        session = None


def run_candidate_whole_frame(recipe_bundle, *, weight_path: Path, rgb,
                             icc_profile: bytes, backend: str = "cpu",
                             cpu_budget: int, device_id: int = 0):
    """Run one explicit native float32 frame and return RGB plus bound evidence.

    The caller supplies decoded RGB and its actual ICC. There are no image
    exports or production side effects, and no retries or quality downgrades.
    Model input/output channels must be declared as axis 1 with static size 3;
    batch and spatial dimensions may be dynamic, with actual batch fixed at 1.
    Input/weight allocation failures, including OOM, also fail the single attempt.
    A process memory limit must be imposed externally, not by this thread budget.
    """
    try:
        return _run_candidate_whole_frame(
            recipe_bundle, weight_path=weight_path, rgb=rgb, icc_profile=icc_profile,
            backend=backend, cpu_budget=cpu_budget, device_id=device_id)
    except CandidateExecutionError:
        raise
    except Exception:  # noqa: BLE001 - input/allocation failures also fail closed.
        raise CandidateExecutionError("whole-frame preparation failed; no retry") from None


def run_candidate_tiled(recipe_bundle, *, weight_path: Path, rgb,
                        icc_profile: bytes, backend: str = "cpu",
                        cpu_budget: int, device_id: int = 0):
    """Native-size tiled run: one session, context windows clipped to the frame.

    Same admission, device, profile and no-fallback gates as the whole-frame
    entry. Each core is copied from a window that adds ``overlap`` context pixels
    on every side, never synthetic padding, so outputs equal a whole-frame run
    exactly when the model's receptive radius is at most ``overlap``. Whether a
    real candidate satisfies that must be shown by an explicit whole-frame
    comparison on matching input; this function does not assume it.
    """
    try:
        return _run_candidate_whole_frame(
            recipe_bundle, weight_path=weight_path, rgb=rgb, icc_profile=icc_profile,
            backend=backend, cpu_budget=cpu_budget, device_id=device_id, tiled=True)
    except CandidateExecutionError:
        raise
    except Exception:  # noqa: BLE001 - input/allocation failures also fail closed.
        raise CandidateExecutionError("tiled preparation failed; no retry") from None
