"""Opt-in CUDA model inference; Darktable development always stays on CPU."""

from __future__ import annotations

import json
import os
import tempfile
from importlib import metadata
from pathlib import Path

from . import gpu_devices, matte
from .colab_jobs import canonical_bytes
from .frontend_install import verify_install
from .model_executor import _read_profile, _require_runtime_version
from .model_lane import node_placement

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def _runtime():
    import onnxruntime as ort

    _require_runtime_version(ort)
    try:
        metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError("CUDA requires an isolated environment without the CPU onnxruntime package")
    try:
        installed = metadata.version("onnxruntime-gpu")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("onnxruntime-gpu is required in the isolated CUDA environment") from exc
    if installed != ort.__version__:
        raise RuntimeError("imported ONNX Runtime differs from the GPU distribution")
    return ort


def cuda_matte(rgb8, model, *, device_id, threads):
    """One session and one inference, with all executed nodes proven on CUDA."""
    import numpy as np
    ort = _runtime()
    if CUDA not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider is unavailable; install the isolated CUDA requirements")
    matte.model_record(model)
    with tempfile.TemporaryDirectory(prefix="rawglow-cuda-matte-") as directory:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(directory) / "inference")
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        requested = {"device_id": str(device_id), "use_tf32": "0"}
        session = ort.InferenceSession(str(model), sess_options=options,
            providers=[(CUDA, requested)], enable_fallback=False, read_config_from_model=False)
        session.disable_fallback()

        def settings():
            actual = session.get_session_options()
            providers, actual_options = session.get_providers(), session.get_provider_options()
            if (providers not in ([CUDA], [CUDA, CPU])
                    or actual.get_session_config_entry("session.disable_cpu_ep_fallback") != "1"
                    or actual.intra_op_num_threads != threads or actual.inter_op_num_threads != 1
                    or actual.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
                    or not actual.enable_profiling
                    or any(str(actual_options.get(CUDA, {}).get(k)) != v
                           for k, v in requested.items())):
                raise RuntimeError("actual CUDA session settings/providers permit fallback or device drift")
            return canonical_bytes({"providers": providers, "options": actual_options})

        try:
            before = settings()
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if (len(inputs) != 1 or len(outputs) != 1
                    or inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)"):
                raise RuntimeError("MODNet requires one float32 input and output")

            class CheckedSession:
                def get_inputs(self):
                    return inputs

                def run(self, *args, **kwargs):
                    values = session.run(*args, **kwargs)
                    if (len(values) != 1 or not isinstance(values[0], np.ndarray)
                            or values[0].dtype != np.float32):
                        raise RuntimeError("CUDA MODNet returned non-float32 output")
                    return values

            result = matte.person_matte(rgb8, model, session=CheckedSession(), threads=threads)
            if settings() != before:
                raise RuntimeError("CUDA providers/options changed during inference")
        finally:
            profile = session.end_profiling()
        events, digest = _read_profile(profile, Path(directory))
        placement = node_placement(events)
        if (set(placement["nodes_by_provider"]) != {CUDA}
                or not placement["heavy_ops_by_provider"].get(CUDA, {}).get("Conv")):
            raise RuntimeError("MODNet profile did not prove all executed nodes on CUDA")
        evidence = {"backend": "cuda", "device_id": device_id,
                    **json.loads(before), "placement": placement, "profile_sha256": digest,
                    "device_verified": True, "runtime_precision_verified": False,
                    "quality_approved": False}
        return result, evidence


class CudaLook:
    def __init__(self, *, install, model, device_id, threads):
        if install is None:
            raise ValueError("CUDA look requires --darktable-install with the pinned AppImage record")
        verify_install(install, full=True)
        self.model = model
        self.device_id, self.threads = device_id, threads
        self.visibility = {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
        try:
            self.gpu = gpu_devices.cuda_device(device_id)
        except (OSError, AttributeError) as exc:
            raise RuntimeError("the NVIDIA CUDA driver is required") from exc
        self.recheck()
        import numpy as np
        _, self.preflight = cuda_matte(np.zeros((512, 512, 3), np.uint8), model,
                                      device_id=device_id, threads=threads)
        self.record = {"backend": "cuda", "development_backend": "cpu", "gpu": self.gpu,
                       "device_environment": self.visibility,
                       "modnet_preflight_verified": True}

    def recheck(self):
        if (any(os.environ.get(key) != value for key, value in self.visibility.items())
                or gpu_devices.cuda_device(self.device_id) != self.gpu):
            raise RuntimeError("CUDA GPU identity changed during the batch")

    def person_matte(self, rgb8):
        return cuda_matte(rgb8, self.model, device_id=self.device_id, threads=self.threads)


def prepare(*, install, model, device_id, threads):
    return CudaLook(install=install, model=model, device_id=device_id, threads=threads)
