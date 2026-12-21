"""CUDA look boundaries use synthetic data and runtime doubles; no GPU acceptance claim."""

import ast
import builtins
import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
from packaging.requirements import Requirement
from PIL import Image

from rawglow import colab_native, colour_cuda, look, matte
from rawglow import look_cuda as lc
from rawglow.colab_jobs import canonical_bytes, file_record, job_identity
from tests.test_look import before_linear_cache_look
from tests.test_look_lane import (  # noqa: F401 - shared synthetic fixtures
    FakeTool,
    look_rig,
    raw,
    rig,
)

UUIDS = ["GPU-00000000-0000-0000-0000-000000000001",
         "GPU-00000000-0000-0000-0000-000000000002"]


@pytest.fixture
def cuda_colour_double(monkeypatch):
    def make(device):
        record = {"strategy": colour_cuda.POLICY, "device": f"cuda:{device}"}
        return SimpleNamespace(record=record, start_image=lambda: None,
                               audit=lambda: {**record, "calls": {"to_oklab": 1}},
                               gaussian=look._gauss, to_lab=look._to_lab, to_linear=look._to_linear)

    monkeypatch.setattr(colour_cuda, "CudaColour", make)


def test_cuda_colour_rejects_unavailable_or_missing_device(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 1)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with pytest.raises(RuntimeError, match="working PyTorch CUDA device cuda:0"):
        colour_cuda.CudaColour(0)
    cuda.is_available = lambda: True
    with pytest.raises(RuntimeError, match="working PyTorch CUDA device cuda:1"):
        colour_cuda.CudaColour(1)


def test_cuda_records_physical_gpu_and_rejects_driver_drift(monkeypatch):
    gpu = {"device_id": 1, "uuid": UUIDS[0], "pci_bus_id": "0000:00:04.0",
           "name": "Tesla T4", "driver_version": "580.1"}
    calls = []
    monkeypatch.setattr(lc, "verify_install", lambda *a, **k: None)
    monkeypatch.setattr(lc.gpu_devices, "cuda_device", lambda device: copy.deepcopy(gpu))
    monkeypatch.setattr(lc, "cuda_matte", lambda rgb, *a, **k: (
        calls.append((rgb.shape, k)) or np.zeros((512, 512), np.float32), {"device_verified": True}))
    backend = lc.prepare(install={"tree": {"path": "/synthetic"}}, model="synthetic.onnx",
                         device_id=1, threads=2)
    assert backend.record["gpu"] == gpu
    assert backend.record["development_backend"] == "cpu"
    assert calls == [((512, 512, 3), {"device_id": 1, "threads": 2})]
    gpu["driver_version"] = "changed"
    with pytest.raises(RuntimeError, match="identity changed"):
        backend.recheck()


def test_cuda_rejects_changed_visibility(monkeypatch):
    monkeypatch.setattr(lc, "verify_install", lambda *a, **k: None)
    monkeypatch.setattr(lc.gpu_devices, "cuda_device", lambda device: {"uuid": UUIDS[0]})
    monkeypatch.setattr(lc, "cuda_matte", lambda *a, **k: (None, {"device_verified": True}))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    backend = lc.prepare(install={}, model="synthetic.onnx", device_id=0, threads=2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    with pytest.raises(RuntimeError, match="identity changed"):
        backend.recheck()



def test_missing_cuda_driver_fails_before_model_preflight(monkeypatch):
    monkeypatch.setattr(lc, "verify_install", lambda *a, **k: None)
    def missing(device):
        raise OSError("synthetic unavailable CUDA driver")
    monkeypatch.setattr(lc.gpu_devices, "cuda_device", missing)
    monkeypatch.setattr(lc, "cuda_matte", lambda *a, **k: pytest.fail("ran model without GPU"))
    with pytest.raises(RuntimeError, match="CUDA driver is required"):
        lc.prepare(install={}, model="synthetic.onnx", device_id=0, threads=2)


def test_cuda_refuses_unpinned_frontend_before_device_queries(monkeypatch):
    monkeypatch.setattr(lc.gpu_devices, "cuda_device", lambda *a: pytest.fail("queried"))
    with pytest.raises(ValueError, match="darktable-install"):
        lc.prepare(install=None, model="x", device_id=0, threads=1)



class Runtime:
    def __init__(self, *, providers=None, events=None, output_dtype=np.float32,
                 option_change=None, after_run=None):
        self.providers = [lc.CUDA, lc.CPU] if providers is None else providers
        self.events = events if events is not None else [
            {"cat": "Node", "args": {"provider": lc.CUDA, "op_name": "Conv"}}]
        self.output_dtype, self.option_change, self.after_run = output_dtype, option_change, after_run
        self.runs, self.ends, self.built = 0, 0, 0
        self.disabled = False

    def construct(self, model, *, sess_options, providers, **kwargs):
        self.built += 1
        self.options, self.requested, self.kwargs = sess_options, providers, kwargs
        self.actual = {lc.CUDA: copy.deepcopy(providers[0][1]), lc.CPU: {}}
        if self.option_change:
            self.option_change(self)
        return self

    def disable_fallback(self):
        self.disabled = True

    def get_session_options(self):
        return self.options

    def get_providers(self):
        return list(self.providers)

    def get_provider_options(self):
        return copy.deepcopy(self.actual)

    def get_inputs(self):
        return [SimpleNamespace(name="input", type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output", type="tensor(float)")]

    def run(self, outputs, feed):
        self.runs += 1
        assert self.disabled and self.kwargs == {
            "enable_fallback": False, "read_config_from_model": False}
        assert self.options.get_session_config_entry("session.disable_cpu_ep_fallback") == "1"
        shape = (1, 1, *feed["input"].shape[2:])
        if self.after_run:
            self.after_run(self)
        return [np.full(shape, 0.7, self.output_dtype)]

    def end_profiling(self):
        from pathlib import Path
        self.ends += 1
        path = Path(self.options.profile_file_prefix + ".json")
        path.write_text(json.dumps(self.events))
        return str(path)


@pytest.fixture
def runtime(monkeypatch):
    def install(double):
        fake = SimpleNamespace(SessionOptions=ort.SessionOptions, ExecutionMode=ort.ExecutionMode,
            get_available_providers=lambda: [lc.CUDA, lc.CPU], InferenceSession=double.construct)
        monkeypatch.setattr(lc, "_runtime", lambda: fake)
        monkeypatch.setattr(lc.matte, "model_record", lambda *a: {"synthetic": True})
        return double
    return install


@pytest.mark.parametrize("providers", [[lc.CUDA], [lc.CUDA, lc.CPU]])
def test_matte_accepts_registration_only_with_cuda_execution(runtime, providers):
    double = runtime(Runtime(providers=providers))
    out, proof = lc.cuda_matte(np.zeros((64, 96, 3), np.uint8), "synthetic.onnx",
                              device_id=1, threads=2)
    assert out.dtype == np.float32 and out.shape == (512, 768)
    assert proof["providers"] == providers
    assert proof["options"][lc.CUDA] == {"device_id": "1", "use_tf32": "0"}
    assert proof["placement"]["nodes_by_provider"] == {lc.CUDA: 1}
    assert proof["device_verified"] is True and proof["quality_approved"] is False
    assert double.runs == double.ends == double.built == 1


@pytest.mark.parametrize("events", [[],
    [{"cat": "Node", "args": {"provider": lc.CUDA, "op_name": "Conv"}},
     {"cat": "Node", "args": {"provider": lc.CPU, "op_name": "Identity"}}],
    [{"cat": "Node", "args": {"provider": lc.CUDA, "op_name": "Conv"}},
     {"cat": "Node", "args": {"provider": "Unknown", "op_name": "Identity"}}],
])
def test_matte_profile_requires_all_nodes_on_cuda(runtime, events):
    double = runtime(Runtime(events=events))
    with pytest.raises(RuntimeError, match="all executed nodes"):
        lc.cuda_matte(np.zeros((64, 96, 3), np.uint8), "synthetic.onnx", device_id=0, threads=2)
    assert double.runs == double.ends == double.built == 1


@pytest.mark.parametrize("change", [
    lambda d: setattr(d, "providers", [lc.CPU]),
    lambda d: setattr(d, "providers", [lc.CPU, lc.CUDA]),
    lambda d: setattr(d, "providers", [lc.CUDA, "Unknown"]),
    lambda d: d.actual[lc.CUDA].update(device_id="9"),
    lambda d: d.actual[lc.CUDA].update(use_tf32="1"),
    lambda d: d.options.add_session_config_entry("session.disable_cpu_ep_fallback", "0"),
])
def test_matte_rejects_fallback_device_or_precision_drift_before_run(runtime, change):
    double = runtime(Runtime(option_change=change))
    with pytest.raises(RuntimeError, match="actual CUDA session"):
        lc.cuda_matte(np.zeros((64, 96, 3), np.uint8), "synthetic.onnx", device_id=0, threads=2)
    assert double.runs == 0 and double.ends == double.built == 1


def test_matte_rejects_provider_drift_after_run(runtime):
    double = runtime(Runtime(after_run=lambda d: d.providers.pop()))
    with pytest.raises(RuntimeError, match="changed during inference"):
        lc.cuda_matte(np.zeros((64, 96, 3), np.uint8), "synthetic.onnx", device_id=0, threads=2)
    assert double.runs == double.ends == double.built == 1


def test_matte_does_not_silently_cast_fp16(runtime):
    double = runtime(Runtime(output_dtype=np.float16))
    with pytest.raises(RuntimeError, match="non-float32"):
        lc.cuda_matte(np.zeros((64, 96, 3), np.uint8), "synthetic.onnx", device_id=0, threads=2)
    assert double.runs == double.ends == double.built == 1


def test_gpu_environment_refuses_cpu_distribution(monkeypatch):
    monkeypatch.setattr(lc.metadata, "version", lambda name: "1.31.0")
    with pytest.raises(RuntimeError, match="without the CPU onnxruntime"):
        lc._runtime()


def test_lens_changes_recipe_identity_but_default_and_explicit_cpu_keep_look_math(
        look_rig, tmp_path, monkeypatch):  # noqa: F811
    golden = json.loads((Path(__file__).parent / "fixtures/look_cpu_recipe_v1.json").read_text())
    assert golden["baseline"] == "3420123602451a3255646f4b199d619ad5221d5f"
    reference = golden["processor_reference"]
    reference_path = Path(__file__).parent / "fixtures" / reference["file"]
    reference_source = reference_path.read_bytes()
    assert hashlib.sha256(reference_source).hexdigest() == reference["sha256"]
    tree = ast.parse(reference_source)
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    assert tree.body[0].name == "_process_look"
    # The old wrapper and look are both frozen. Encoding still uses the same
    # installed libraries, without a cross-platform pixel golden; the source
    # pins below also bind the current algorithm and shared metadata writer.
    for relative, expected_sha in reference["shared_source_sha256"].items():
        assert hashlib.sha256((Path(__file__).parents[1] / relative).read_bytes()).hexdigest() == expected_sha
    namespace = {"__package__": "rawglow"}
    exec(compile(reference_source, str(reference_path), "exec"), namespace)  # noqa: S102 - trusted SHA-bound test fixture
    captured = []
    monkeypatch.setattr(lc, "prepare", lambda **kw: pytest.fail("CPU probed CUDA"))
    original_import = builtins.__import__

    def no_upscale(name, globals=None, locals=None, fromlist=(), level=0):
        if name.endswith("upscale") or "upscale" in (fromlist or ()):
            pytest.fail("CPU imported the SR module")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_upscale)
    raw(look_rig)

    def capture(**kwargs):
        captured.append(kwargs)
        return {"completed": [], "failed": []}

    look_rig.run_look(batch_runner=capture)
    look_rig.run_look(backend="cpu", batch_runner=capture)
    previous = copy.deepcopy(golden["recipe"])
    expected = golden["recipe"]
    expected["darktable"]["options"]["binary"] = str(tmp_path / "darktable-cli")
    previous["darktable"]["options"]["binary"] = str(tmp_path / "darktable-cli")
    expected["pipeline"].update(do_lens=True, lens_correction=colab_native.LENS_POLICY)
    source = {**file_record(look_rig.inputs / "test.ARW"), "relative_name": "test.ARW"}
    expected_job = job_identity(source, expected)
    assert expected_job != job_identity(source, previous)
    assert expected["code_commit"] == "a" * 40  # same fixed commit, never removed from identity
    for call in captured:
        assert canonical_bytes(call["recipe"]) == canonical_bytes(expected)
        assert job_identity(source, call["recipe"]) == expected_job

    context = SimpleNamespace(original=look_rig.inputs / "test.ARW", developed=tmp_path / "source.tif",
        working_icc=look_rig.icc, input_icc=look_rig.icc,
        decode=lambda path: (look_rig.pixels.astype(np.float32) / 65535, {"synthetic": True}),
        audit=lambda: {"synthetic": True})
    original_pixels = look_rig.pixels.tobytes()
    directory = tmp_path / "old-main"
    directory.mkdir()
    reference_params = copy.deepcopy(expected["pipeline"]["look"])
    spec = {"params": reference_params, "face_model": tmp_path / "y.onnx",
            "matte_model": tmp_path / "m.onnx", "tool": FakeTool(), "shadow_denoise": None}
    with monkeypatch.context() as old_main:
        old_main.setattr(look, "apply_look", before_linear_cache_look().apply_look)
        assert namespace["_process_look"](context.developed, directory / "image", context,
                                        expected["pipeline"], spec) == look_rig.icc
    assert reference_params == expected["pipeline"]["look"]
    # All three calls share one ICC profile, including its creation time.
    for name, call in zip(("default", "explicit"), captured):
        directory = tmp_path / name
        directory.mkdir()
        call["develop"](context.original, context.developed, source["sha256"])
        assert call["process"](context.developed, directory / "image", context,
                               call["recipe"]["pipeline"]) == look_rig.icc
    old_dir = tmp_path / "old-main"
    old_master = (old_dir / "image.tif").read_bytes()
    old_preview = (old_dir / "image.png").read_bytes()
    with Image.open(old_dir / "image.png") as before:
        for name in ("default", "explicit"):
            directory = tmp_path / name
            assert (directory / "image.tif").read_bytes() == old_master
            assert (directory / "image.png").read_bytes() != old_preview
            with Image.open(directory / "image.png") as after:
                assert after.mode == before.mode and after.size == before.size
                assert after.tobytes() == before.tobytes()
                assert after.info["icc_profile"] == before.info["icc_profile"] == look_rig.icc
    old_sidecar = json.loads((tmp_path / "old-main/image.json").read_bytes())
    for name in ("default", "explicit"):
        current = json.loads((tmp_path / name / "image.json").read_bytes())
        assert current.pop("lens_correction")["status"] == "synthetic_lens_execution"
        assert all(seconds >= 0 for seconds in current["look_audit"].pop("stage_seconds").values())
        assert current == old_sidecar
    assert look_rig.pixels.tobytes() == original_pixels
    sidecar = json.loads((tmp_path / "default/image.json").read_bytes())
    assert sidecar["faces"] and sidecar["matte_used"]
    assert "upscale" not in sidecar


@pytest.fixture
def upscale_wiring(look_rig, monkeypatch, tmp_path, cuda_colour_double):  # noqa: F811
    from rawglow import upscale
    from rawglow.local_jobs import LocalJobs
    from rawglow.look import LOOK_V1

    calls, prepared, processed, rechecked = [], [], [], []
    cuda = SimpleNamespace(record={"backend": "cuda", "development_backend": "cpu",
        "gpu": {"uuid": UUIDS[0]}}, preflight={"device_verified": True}, recheck=lambda: None,
        person_matte=lambda rgb: (np.ones((8, 8), np.float32), {"device_verified": True}))
    sr = SimpleNamespace(record={"scale": 2, "strength": 0.5, "engine": "synthetic-cuda"},
                         model_record={"name": "synthetic-x2", "sha256": "c" * 64},
                         recheck=lambda: rechecked.append(True))
    audit = {"scale": 2, "synthetic_execution": True, "quality_approved": False}

    def process(pixels, destination, icc, *, source_master, metadata_tool):
        import tifffile

        assert pixels.dtype == np.uint16 and icc == look_rig.icc
        assert np.array_equal(tifffile.imread(source_master), pixels)
        assert destination.name == "image-x2.tif" and destination != source_master
        processed.append({"pixels": pixels.copy(), "destination": destination,
                          "source_master": source_master, "metadata_tool": metadata_tool})
        return copy.deepcopy(audit)

    sr.process = process
    monkeypatch.setattr(upscale, "prepare", lambda **kw: prepared.append(kw) or sr)
    monkeypatch.setattr(lc, "prepare", lambda **kw: cuda)
    monkeypatch.setattr(matte, "model_record", lambda p: {
        "name": "modnet", "sha256": "b" * 64, "runtime": "onnxruntime_cpu_1.31.0"})
    monkeypatch.setattr(colab_native, "verify_install", lambda *a, **kw: None)
    monkeypatch.setattr(colab_native, "install_record_identity", lambda r: {"synthetic": True})
    monkeypatch.setattr(colab_native, "run_batch",
                        lambda **kw: calls.append(kw) or {"completed": [], "failed": []})
    tool = FakeTool()
    model = tmp_path / upscale.MODEL_NAME
    install = {"wrapper": {"path": str(tmp_path / "darktable-cli")}}

    def run(enabled=True, **kwargs):
        return colab_native.run_native_baseline(
            repo_dir=tmp_path, repo_commit="a" * 40, input_dir=look_rig.inputs,
            output_dir=look_rig.outputs, jobs=LocalJobs(tmp_path / "jobs"),
            darktable_install=install, backend="cuda", device=1, cpu_budget=3,
            look={"params": LOOK_V1, "face_model": tmp_path / "y.onnx",
                  "matte_model": tmp_path / "m.onnx", "metadata_tool": tool},
            upscale={"scale": 2, "model": model} if enabled else None, **kwargs)

    raw(look_rig)
    return SimpleNamespace(run=run, calls=calls, prepared=prepared, processed=processed,
                           rechecked=rechecked, sr=sr, audit=audit, tool=tool, model=model,
                           look=look_rig, root=tmp_path)


def test_upscale_recipe_binds_model_settings_and_rechecks(upscale_wiring):
    w = upscale_wiring
    w.run(False)
    w.run()
    native, sr_call = w.calls
    recipe = sr_call["recipe"]
    assert w.prepared == [{"model": w.model, "device_id": 1, "threads": 3, "strength": 0.5}]
    assert "upscale" not in native["recipe"]["pipeline"]
    assert recipe["pipeline"]["upscale"] == w.sr.record
    assert recipe["models"] == [*native["recipe"]["models"], w.sr.model_record]
    assert recipe["darktable"]["options"]["disable_opencl"] is True
    assert recipe["mode"] == "native_cuda_look"
    source = {"sha256": "a" * 64, "relative_name": "synthetic.ARW"}
    assert job_identity(source, recipe) != job_identity(source, native["recipe"])
    frozen = json.loads(canonical_bytes(recipe))
    sr_call["verify_recipe"](frozen)
    assert w.rechecked
    w.sr.record["strength"] = 0.7
    with pytest.raises(ValueError, match="upscale execution record changed"):
        sr_call["verify_recipe"](frozen)
    w.sr.record["strength"] = 0.5
    w.sr.model_record["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="look model files changed"):
        sr_call["verify_recipe"](frozen)


def test_upscale_uses_same_look_pixels_and_keeps_native_outputs(upscale_wiring, monkeypatch):
    w = upscale_wiring
    from rawglow import faces

    # Actual SR runs on CUDA even without a face; its proof stays separate from MODNet.
    monkeypatch.setattr(faces, "detect_faces", lambda *a: [])
    w.run(False)
    w.run()
    context = SimpleNamespace(original=w.look.inputs / "test.ARW", developed=w.root / "source.tif",
        working_icc=w.look.icc,
        decode=lambda path: (w.look.pixels.astype(np.float32) / 65535, {"synthetic": True}),
        audit=lambda: {"synthetic": True})
    for name, call in zip(("native", "sr"), w.calls):
        directory = w.root / name
        directory.mkdir()
        call["develop"](context.original, context.developed,
                        file_record(context.original)["sha256"])
        assert call["process"](context.developed, directory / "image", context,
                               call["recipe"]["pipeline"]) == w.look.icc
    for suffix in ("tif", "png"):
        assert (w.root / "native" / f"image.{suffix}").read_bytes() == (
            w.root / "sr" / f"image.{suffix}").read_bytes()
    native = json.loads((w.root / "native/image.json").read_bytes())
    sidecar = json.loads((w.root / "sr/image.json").read_bytes())
    assert "upscale" not in native and sidecar["upscale"] == w.audit
    assert sidecar["gpu_inference_run"] is True and sidecar["quality_approved"] is False
    assert sidecar["execution"]["modnet"] is None
    assert len(w.processed) == 1
    call = w.processed[0]
    assert call["destination"] == w.root / "sr/image-x2.tif"
    assert call["source_master"] == w.root / "sr/image.tif" and call["metadata_tool"] is w.tool


def test_upscale_process_failure_is_propagated(upscale_wiring):
    w = upscale_wiring
    w.run()

    def refuse(*args, **kwargs):
        raise RuntimeError("synthetic SR failed")

    w.sr.process = refuse
    context = SimpleNamespace(original=w.look.inputs / "test.ARW", developed=w.root / "source.tif",
        working_icc=w.look.icc,
        decode=lambda path: (w.look.pixels.astype(np.float32) / 65535, {}), audit=lambda: {})
    directory = w.root / "failed"
    directory.mkdir()
    (call,) = w.calls
    call["develop"](context.original, context.developed, file_record(context.original)["sha256"])
    with pytest.raises(RuntimeError, match="synthetic SR failed"):
        call["process"](context.developed, directory / "image", context, call["recipe"]["pipeline"])
    assert (directory / "image.tif").is_file()
    assert not (directory / "image.json").exists() and not (directory / "completion.json").exists()


@pytest.mark.parametrize("refusal", ["cpu", "no-look", "drive", "custom-store", "custom-runner"])
def test_upscale_rejects_unsupported_routes_before_any_work(tmp_path, monkeypatch, refusal):
    from rawglow.local_jobs import LocalJobs

    monkeypatch.setattr(colab_native, "verify_checkout", lambda *a: pytest.fail("read checkout"))
    kwargs = {"repo_dir": tmp_path, "repo_commit": "a" * 40, "input_dir": tmp_path / "raw",
              "output_dir": tmp_path / "out", "backend": "cuda", "look": {"synthetic": True},
              "jobs": LocalJobs(tmp_path / "jobs"), "upscale": {"scale": 2, "model": "x.onnx"}}
    if refusal == "cpu":
        kwargs["backend"] = "cpu"
    elif refusal == "no-look":
        kwargs["look"] = None
    elif refusal == "drive":
        kwargs.update(jobs=None, drive=object(), refined_folder="x", children=lambda *a: [],
                      upload=lambda *a: None)
    elif refusal == "custom-store":
        kwargs["jobs"] = SimpleNamespace(supports_upscale=True)
    else:
        kwargs["batch_runner"] = lambda **kw: pytest.fail("custom runner called")
    with pytest.raises(ValueError, match="CUDA.*look|LocalJobs"):
        colab_native.run_native_baseline(**kwargs)


def test_cuda_recipe_records_devices_and_cannot_reuse_cpu_identity(look_rig, monkeypatch,
                                                                  cuda_colour_double):  # noqa: F811
    captured = []
    monkeypatch.setattr(matte, "model_record", lambda p: {
        "name": "modnet", "sha256": "b" * 64, "runtime": "onnxruntime_cpu_1.31.0"})
    adapter = SimpleNamespace(record={"backend": "cuda", "gpu": {"uuid": "GPU-A", "driver": "580"},
        "development_backend": "cpu"}, preflight={"device_verified": True}, recheck=lambda: None)
    monkeypatch.setattr(lc, "prepare", lambda **kw: adapter)
    monkeypatch.setattr(colab_native, "verify_install", lambda *a, **kw: None)
    monkeypatch.setattr(colab_native, "install_record_identity", lambda r: {"synthetic": True})
    record = {"wrapper": {"path": str(look_rig.outputs.parent / "darktable-cli")}}

    def capture(**kwargs):
        captured.append(kwargs)
        return {"completed": [], "failed": []}

    look_rig.run_look(batch_runner=capture)
    look_rig.run_look(backend="cuda", darktable_install=record, batch_runner=capture)
    cpu, cuda = [call["recipe"] for call in captured]
    assert "execution_backend" not in cpu and cpu["darktable"]["options"]["disable_opencl"] is True
    assert cuda["execution_backend"] == adapter.record
    assert "cuda_colour" not in cpu["pipeline"]
    assert cuda["pipeline"]["cuda_colour"] == {"strategy": colour_cuda.POLICY, "device": "cuda:0"}
    assert cuda["mode"] == "native_cuda_look" and cuda["gpu_inference_verified"] is True
    assert cuda["darktable"]["options"]["disable_opencl"] is True
    # The same CPU exporter must be used even when the model adapter has no export method.
    original = raw(look_rig)
    captured[1]["develop"](original, look_rig.outputs.parent / "cuda-developed.tif",
                           file_record(original)["sha256"])
    assert look_rig.exported == [original.name]
    assert cuda["models"][1]["runtime"] == "onnxruntime_cuda_1.31.0"
    source = {"sha256": "a" * 64, "relative_name": "synthetic.ARW"}
    assert job_identity(source, cpu) != job_identity(source, cuda)
    frozen = json.loads(canonical_bytes(cuda))
    captured[1]["verify_recipe"](frozen)
    changed_strategy = copy.deepcopy(frozen)
    changed_strategy["pipeline"]["cuda_colour"]["strategy"] += "-other"
    assert job_identity(source, changed_strategy) != job_identity(source, frozen)
    adapter.record["gpu"]["uuid"] = "GPU-B"
    with pytest.raises(ValueError, match="CUDA execution record changed"):
        captured[1]["verify_recipe"](frozen)
    assert job_identity(source, frozen) != job_identity(source, cuda)


def test_cuda_processor_records_colour_strategy(look_rig, monkeypatch, cuda_colour_double):  # noqa: F811
    gpu = {"device_id": 0, "uuid": UUIDS[0], "driver_version": "580.1", "name": "Tesla T4"}
    proof = {"device_verified": True, "quality_approved": False}
    calls = []
    monkeypatch.setattr(lc, "verify_install", lambda *a, **k: None)
    monkeypatch.setattr(lc.gpu_devices, "cuda_device", lambda _: dict(gpu))

    def cuda_matte(rgb, *args, **kwargs):
        calls.append(rgb.shape)
        return np.ones((8, 8), np.float32), dict(proof)

    monkeypatch.setattr(lc, "cuda_matte", cuda_matte)
    monkeypatch.setattr(matte, "person_matte", lambda *a: pytest.fail("CUDA used CPU matte"))
    monkeypatch.setattr(matte, "model_record", lambda p: {
        "name": "modnet", "sha256": "b" * 64, "runtime": "onnxruntime_cpu_1.31.0"})
    monkeypatch.setattr(colab_native, "verify_install", lambda *a, **kw: None)
    monkeypatch.setattr(colab_native, "install_record_identity", lambda r: {"synthetic": True})
    raw(look_rig)
    install = {"wrapper": {"path": str(look_rig.outputs.parent / "darktable-cli")}}
    report = look_rig.run_look(backend="cuda", darktable_install=install)
    assert len(report["completed"]) == 1 and not report["failed"]
    sidecar = json.loads(next(look_rig.outputs.glob("*/image.json")).read_bytes())
    assert len(calls) == 2 and calls[0] == (512, 512, 3)  # preflight, then real processor
    assert sidecar["gpu_inference_run"] is True and sidecar["matte_used"] is True
    assert sidecar["execution"]["development_backend"] == "cpu"
    assert sidecar["execution"]["gpu"] == gpu
    assert sidecar["execution"]["modnet"] == proof
    assert sidecar["look_audit"]["cuda_colour"] == {"strategy": colour_cuda.POLICY, "device": "cuda:0",
                                                    "calls": {"to_oklab": 1}}
    assert "darktable" not in sidecar["execution"]
    assert sidecar["quality_approved"] is False


@pytest.mark.parametrize("params", [{"backend": "auto"}, {"backend": "cuda"},
    {"device": True}, {"device": -1}, {"device": 1}])
def test_backend_refusals_happen_before_export(rig, params):  # noqa: F811
    with pytest.raises(ValueError):
        rig.run(**params)
    assert not rig.exported


def _cuda_extra():
    # Keep the lightweight contract importable on Python 3.10, without tomllib.
    root = Path(__file__).resolve().parents[1]
    text = (root / "pyproject.toml").read_text()
    block = re.search(r"(?ms)^\[project\.optional-dependencies\]\s*\n(.*?)(?=^\[|\Z)", text)
    assert block is not None
    value = re.search(r"(?ms)^cuda\s*=\s*(\[.*?\])", block.group(1))
    assert value is not None
    requirements = ast.literal_eval(value.group(1))
    assert isinstance(requirements, list) and all(isinstance(item, str) for item in requirements)
    return root, text, [Requirement(item) for item in requirements]


def test_gpu_dependency_is_only_the_optional_extra_and_cpu_defaults_are_preserved():
    root, metadata, requirements = _cuda_extra()
    assert len(requirements) == 1
    requirement = requirements[0]
    assert requirement.name == "onnxruntime-gpu" and str(requirement.specifier) == "==1.31.0"
    assert requirement.extras == set() and requirement.marker is not None
    assert len(re.findall(r"onnxruntime[-_]gpu", metadata, flags=re.IGNORECASE)) == 1
    runtime = (root / "requirements/runtime.txt").read_bytes()
    assert hashlib.sha256(runtime).hexdigest() == (
        "86ea7dd6b248eff686edbfcbd877913a74415033d76badc41f58ba60c5e231ab")
    assert '{file = ["requirements/runtime.txt"]}' in metadata
    files = [*root.glob("requirements*.txt"), *(root / "requirements").iterdir()]
    for path in files:
        if path.is_file():
            assert not re.search(r"onnxruntime[-_]gpu", path.read_text(), flags=re.IGNORECASE), path
    assert not (root / "requirements/look-cuda.in").exists()


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"python_version": "3.10"}, False), ({"python_version": "3.11"}, False),
    ({"python_version": "3.13"}, False), ({"sys_platform": "darwin"}, False),
    ({"sys_platform": "win32"}, False), ({"platform_machine": "aarch64"}, False),
    ({"platform_python_implementation": "PyPy"}, False),
])
def test_cuda_extra_markers_select_only_the_supported_environment(change, expected):
    _, _, requirements = _cuda_extra()
    environment = {"python_version": "3.12", "sys_platform": "linux",
                   "platform_machine": "x86_64", "platform_python_implementation": "CPython"}
    assert requirements[0].marker.evaluate({**environment, **change}) is expected
