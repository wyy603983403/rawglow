"""Synthetic SR arithmetic and fail-closed runtime evidence; no model or GPU."""

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rawglow import gpu_devices, look_cuda, upscale


def _event(provider=upscale.CUDA, op="Conv", *, name="conv_kernel_time", cat="Node"):
    return {"cat": cat, "name": name, "args": {"provider": provider, "op_name": op}}


def _profile(tmp_path, events):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(events))
    return path


def test_upscale_is_explicit_and_requires_cuda():
    assert upscale.validate_options(None, None, backend="cpu") is None
    assert upscale.validate_options(2, None, backend="cuda") == {"scale": 2, "strength": 0.5}
    with pytest.raises(ValueError):
        upscale.validate_options(None, 0.5, backend="cuda")
    with pytest.raises(ValueError):
        upscale.validate_options(2, 0.5, backend="cpu")


@pytest.mark.parametrize("strength", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_strength_cannot_enter_an_sr_recipe(strength):
    with pytest.raises(ValueError):
        upscale.validate_options(2, strength, backend="cuda")


def test_strength_recipe_uses_six_decimal_half_up_units():
    assert upscale.validate_options(2, 0.1234565, backend="cuda")["strength"] == 0.123457
    assert upscale.validate_options(2, 0.0000005, backend="cuda")["strength"] == 0.000001
    assert upscale.validate_options(2, 0, backend="cuda")["strength"] == 0
    assert upscale.validate_options(2, 1, backend="cuda")["strength"] == 1


def test_integer_mix_keeps_endpoints_and_rounds_ties_up_without_overflow():
    lanczos = np.array([[[0, 1, 65534], [65535, 2, 100]]], np.uint16)
    gan = np.array([[[1, 2, 65535], [0, 3, 101]]], np.uint16)
    saved_lanczos, saved_gan = lanczos.copy(), gan.copy()
    np.testing.assert_array_equal(upscale.mix_rgb16(lanczos, gan, 0), lanczos)
    np.testing.assert_array_equal(upscale.mix_rgb16(lanczos, gan, 1), gan)
    np.testing.assert_array_equal(
        upscale.mix_rgb16(lanczos, gan, 0.5),
        np.array([[[1, 2, 65535], [32768, 3, 101]]], np.uint16),
    )
    np.testing.assert_array_equal(
        upscale.mix_rgb16(lanczos, gan, 0.3),
        np.array([[[0, 1, 65534], [45875, 2, 100]]], np.uint16),
    )
    np.testing.assert_array_equal(lanczos, saved_lanczos)
    np.testing.assert_array_equal(gan, saved_gan)


@pytest.mark.parametrize("shape", [(18, 22), (6, 18), (4, 6)])
def test_tiling_preserves_coordinates_and_covers_irregular_last_cores(shape):
    image = np.linspace(0, 1, shape[0] * shape[1] * 3, dtype=np.float32).reshape(*shape, 3)
    seen = []

    def nearest(patch):
        seen.append(patch.shape)
        return np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1)

    result, geometry = upscale.tiled_x2(image, nearest, tile=8, overlap=2, context=4)
    expected = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
    assert result.dtype == np.float32 and result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=2e-7)
    assert seen and all(h <= 16 and w <= 16 for h, w, _ in seen)
    assert geometry["tile_calls"] == len(seen)
    if shape == (18, 22):
        assert geometry["seams_x_output"] and geometry["seams_y_output"]
        assert len(seen) > 1


@pytest.mark.parametrize("output", [
    lambda x: x.astype(np.float64),
    lambda x: x[:-1],
    lambda x: np.full(x.shape, np.nan, np.float32),
])
def test_invalid_model_output_is_not_cast_resized_or_used(output):
    image = np.zeros((4, 6, 3), np.float32)
    with pytest.raises(ValueError):
        upscale.tiled_x2(image, lambda x: output(np.repeat(np.repeat(x, 2, 0), 2, 1)),
                         tile=8, overlap=2, context=4)


def test_profile_proves_executed_cuda_conv_and_ignores_only_explicit_bookkeeping(tmp_path):
    path = _profile(tmp_path, [
        {"cat": "Session", "name": "model_run"},
        {"cat": "Node", "name": "conv_fence_before"},
        _event(), _event(op="Resize", name="resize_kernel_time"),
    ])
    evidence = upscale.profile_evidence(path)
    assert evidence["execution_events"] == 2
    assert evidence["placement"]["nodes_by_provider"] == {upscale.CUDA: 2}
    assert evidence["CPU_execution_events"] == evidence["unknown_execution_events"] == 0
    assert evidence["all_execution_events_proven_allowed"] is True
    assert evidence["profile"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("events", [
    [], [_event(upscale.CPU)], [_event("OtherExecutionProvider")],
    [_event(), {"cat": "Node", "name": "unknown_kernel_time", "args": {"op_name": "Conv"}}],
    [_event(), {"cat": "Node", "name": "unclassified", "args": {}}],
    [_event(), _event(cat="Session")],
    [_event(op="Resize")],
    [{"cat": "Node", "name": "conv_kernel_time", "args": "malformed"}],
])
def test_profile_rejects_cpu_unknown_and_missing_execution_even_with_registered_cuda(tmp_path, events):
    with pytest.raises(ValueError):
        upscale.profile_evidence(_profile(tmp_path, events))


def test_profile_rejects_nonfinite_json_and_symlink(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text('[{"cat":"Session","name":"event","duration":NaN}]')
    with pytest.raises(ValueError):
        upscale.profile_evidence(path)
    path.write_text(json.dumps([_event()]))
    alias = tmp_path / "alias.json"
    alias.symlink_to(path)
    with pytest.raises(ValueError):
        upscale.profile_evidence(alias)


def test_unknown_graph_is_rejected_before_runtime_or_gpu_access(tmp_path, monkeypatch):
    model = tmp_path / upscale.MODEL_NAME
    model.write_bytes(b"unknown graph, even if its advertised I/O looks right")

    def forbidden():
        raise AssertionError("unknown bytes reached ORT")

    monkeypatch.setattr(look_cuda, "_runtime", forbidden)
    with pytest.raises(ValueError, match="pinned"):
        upscale.prepare(model=model, device_id=0, threads=2)


class _Options:
    def __init__(self):
        self.config = {}

    def add_session_config_entry(self, key, value):
        self.config[key] = value

    def get_session_config_entry(self, key):
        return self.config[key]


class _Runtime:
    __version__ = "1.31.0"
    ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential")
    SessionOptions = _Options

    def __init__(self):
        self.session, self.option_override, self.output_transform = None, {}, lambda x: [x]
        self.profile_events, self.io_type, self.after_run = [_event()], "tensor(float)", None
        self.input_shape, self.output_shape = [1, 3, 8, 8], [1, 3, 16, 16]

    def get_available_providers(self):
        return [upscale.CUDA, upscale.CPU]

    def InferenceSession(self, payload, *, sess_options, providers, **kwargs):
        assert payload == b"synthetic pinned graph"
        assert kwargs == {"enable_fallback": False, "read_config_from_model": False}
        self.session = _Session(self, sess_options, providers)
        return self.session


class _Session:
    def __init__(self, runtime, options, providers):
        self.runtime, self.options = runtime, options
        self.actual = {upscale.CUDA: {**providers[0][1], **runtime.option_override}}
        self.run_calls = self.end_calls = 0
        self.fallback_disabled = False

    def disable_fallback(self):
        self.fallback_disabled = True

    def get_providers(self):
        # Implicit CPU registration is legal; actual CPU execution is rejected.
        return [upscale.CUDA, upscale.CPU]

    def get_provider_options(self):
        return copy.deepcopy(self.actual)

    def get_session_options(self):
        return self.options

    def get_inputs(self):
        return [SimpleNamespace(name="input", type=self.runtime.io_type, shape=self.runtime.input_shape)]

    def get_outputs(self):
        return [SimpleNamespace(name="output", type=self.runtime.io_type, shape=self.runtime.output_shape)]

    def run(self, names, feeds):
        self.run_calls += 1
        assert self.fallback_disabled and names == ["output"]
        tensor = feeds["input"]
        assert tensor.dtype == np.float32 and tensor.shape == (1, 3, 8, 8)
        value = np.repeat(np.repeat(tensor, 2, axis=2), 2, axis=3)
        if self.runtime.after_run is not None:
            self.runtime.after_run(self)
        return self.runtime.output_transform(value)

    def end_profiling(self):
        self.end_calls += 1
        path = Path(self.options.profile_file_prefix + "-double.json")
        path.write_text(json.dumps(self.runtime.profile_events))
        return str(path)


@pytest.fixture
def synthetic_runtime(tmp_path, monkeypatch):
    import tifffile
    from PIL import ImageCms

    runtime, identity, metadata_calls = _Runtime(), {"uuid": "GPU-synthetic", "ordinal": 0}, []
    model = tmp_path / upscale.MODEL_NAME
    model.write_bytes(b"synthetic pinned graph")
    # A small synthetic graph exercises the real runtime boundary without allocating 2048² arrays.
    monkeypatch.setattr(upscale, "MODEL_BYTES", model.stat().st_size)
    monkeypatch.setattr(upscale, "MODEL_SHA256", hashlib.sha256(model.read_bytes()).hexdigest())
    monkeypatch.setattr(upscale, "FIXED_SIZE", 8)
    monkeypatch.setattr(upscale.platform, "python_implementation", lambda: "CPython")
    monkeypatch.setattr(upscale.platform, "python_version_tuple", lambda: ("3", "12", "14"))
    monkeypatch.setattr(upscale.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(look_cuda, "_runtime", lambda: runtime)
    monkeypatch.setattr(gpu_devices, "cuda_device", lambda _: dict(identity))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)

    def metadata(tool, source, destination, icc):
        metadata_calls.append((tool, source, destination, icc))
        return {"verified": True, "synthetic": True}

    monkeypatch.setitem(sys.modules, "rawglow.upscale_metadata",
                        SimpleNamespace(carry_upscaled_metadata=metadata))
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rgb = (np.arange(4 * 6 * 3, dtype=np.uint16).reshape(4, 6, 3) * 911)
    master = tmp_path / "master.tif"
    tifffile.imwrite(master, rgb, photometric="rgb", iccprofile=icc, metadata=None)
    runner = upscale.prepare(model=model, device_id=0, threads=2, strength=0.5)
    return SimpleNamespace(runtime=runtime, runner=runner, rgb=rgb, icc=icc, master=master,
                           destination=tmp_path / "image-x2.tif", metadata_calls=metadata_calls,
                           identity=identity, model=model)


def _process(case):
    return case.runner.process(case.rgb, case.destination, case.icc,
                               source_master=case.master, metadata_tool=object())


def test_runtime_double_keeps_source_pixels_icc_and_actual_cuda_profile(synthetic_runtime):
    import cv2
    import tifffile

    case = synthetic_runtime
    before = case.master.read_bytes()
    audit = _process(case)
    nearest = np.repeat(np.repeat(case.rgb, 2, 0), 2, 1)
    lanczos = cv2.resize(case.rgb, (12, 8), interpolation=cv2.INTER_LANCZOS4)
    expected = ((lanczos.astype(np.uint32) + nearest.astype(np.uint32) + 1) // 2).astype(np.uint16)
    with tifffile.TiffFile(case.destination) as image:
        np.testing.assert_array_equal(image.asarray(), expected)
        assert bytes(image.pages[0].tags[34675].value) == case.icc
    assert case.master.read_bytes() == before
    assert audit["shape"] == [8, 12, 3] and audit["dtype"] == "uint16"
    assert audit["quality_approved"] is False and audit["execution"]["backend"] == "cuda"
    assert audit["execution"]["all_execution_events_proven_allowed"] is True
    assert audit["execution"]["runtime_precision_verified"] is False
    profile = case.destination.with_name("image-x2-profile.json")
    assert audit["profile"]["sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
    assert audit["icc_sha256"] == hashlib.sha256(case.icc).hexdigest()
    assert case.runtime.session.end_calls == 1 and len(case.metadata_calls) == 1


@pytest.mark.parametrize("options", [
    {"use_tf32": "1"}, {"device_id": "1"}, {"cudnn_conv_algo_search": "EXHAUSTIVE"},
    {"arena_extend_strategy": "kNextPowerOfTwo"},
])
def test_wrong_actual_cuda_options_fail_before_forward(synthetic_runtime, options):
    case = synthetic_runtime
    case.runtime.option_override = options
    with pytest.raises(ValueError, match="settings|fallback|drift"):
        _process(case)
    assert case.runtime.session.run_calls == 0 and case.metadata_calls == []


def test_half_precision_io_is_rejected_before_forward(synthetic_runtime):
    case = synthetic_runtime
    case.runtime.io_type = "tensor(float16)"
    with pytest.raises(ValueError, match="I/O"):
        _process(case)
    assert case.runtime.session.run_calls == 0


@pytest.mark.parametrize("side", ["input", "output"])
def test_wrong_fixed_graph_shape_is_rejected_before_forward(synthetic_runtime, side):
    case = synthetic_runtime
    setattr(case.runtime, side + "_shape", [1, 3, 8, 10])
    with pytest.raises(ValueError, match="I/O"):
        _process(case)
    assert case.runtime.session.run_calls == 0


@pytest.mark.parametrize("transform", [
    lambda x: [x.astype(np.float16)], lambda x: [x[:, :, :-1]],
    lambda x: [np.full_like(x, np.nan)], lambda x: [x, x],
])
def test_runtime_output_failures_preserve_failure_without_metadata(synthetic_runtime, transform):
    case = synthetic_runtime
    case.runtime.output_transform = transform
    with pytest.raises(ValueError, match="output"):
        _process(case)
    assert case.runtime.session.end_calls == 1
    assert not case.destination.exists() and case.metadata_calls == []


def test_cpu_execution_is_not_published_even_when_cuda_is_registered(synthetic_runtime):
    case = synthetic_runtime
    case.runtime.profile_events = [_event(), _event(upscale.CPU, op="Resize")]
    with pytest.raises(ValueError, match="CPU|unknown"):
        _process(case)
    assert case.metadata_calls == []


def test_provider_options_drift_is_not_a_successful_sr_output(synthetic_runtime):
    case = synthetic_runtime
    case.runtime.after_run = lambda session: session.actual[upscale.CUDA].update(use_tf32="1")
    with pytest.raises(ValueError, match="changed|drift"):
        _process(case)
    assert case.metadata_calls == []


@pytest.mark.parametrize("change", ["model", "device", "visibility", "runtime"])
def test_batch_recheck_rejects_identity_changes(synthetic_runtime, monkeypatch, change):
    case = synthetic_runtime
    if change == "model":
        case.model.write_bytes(b"changed synthetic graph")
    elif change == "device":
        case.identity["uuid"] = "GPU-other"
    elif change == "visibility":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    else:
        case.runtime.__version__ = "1.31.1"
    with pytest.raises(ValueError):
        case.runner.recheck()


def test_valid_digest_does_not_admit_a_symlinked_model(synthetic_runtime, tmp_path):
    alias = tmp_path / "model-alias.onnx"
    alias.symlink_to(synthetic_runtime.model)
    with pytest.raises(ValueError):
        upscale.model_record(alias)


def test_actual_sr_writer_and_jobs_completion_share_the_five_artifact_contract(synthetic_runtime):
    import shutil

    from PIL import Image

    from rawglow.colab_jobs import build_completion, canonical_bytes, job_identity
    from rawglow.local_jobs import LocalJobs

    case = synthetic_runtime
    directory = case.destination.parent
    native = directory / "image.tif"
    shutil.copyfile(case.master, native)
    Image.fromarray((case.rgb >> 8).astype(np.uint8)).save(directory / "image.png", icc_profile=case.icc)
    audit = case.runner.process(case.rgb, case.destination, case.icc, source_master=native, metadata_tool=object())
    (directory / "image.json").write_bytes(canonical_bytes({"upscale": audit}))
    job = job_identity({"sha256": "a" * 64}, {"pipeline": {"upscale": case.runner.record}})
    completion = build_completion(job, directory, shape=case.rgb.shape, icc=case.icc)
    assert completion["schema_version"] == 2
    assert [record["name"] for record in completion["artifacts"]] == [
        "image.tif", "image.png", "image.json", "image-x2.tif", "image-x2-profile.json"]
    store = LocalJobs(directory / "published")
    for record in completion["artifacts"]:
        store.publish(directory / record["name"], job)
    marker = directory / "completion.json"
    marker.write_bytes(canonical_bytes(completion))
    store.publish(marker, job)
    assert store.complete(job) is True


def test_runtime_model_pin_matches_optional_lock_and_checkpoint_provenance():
    import yaml

    root = Path(__file__).resolve().parents[1]
    lock = yaml.safe_load((root / "models.lock.yaml").read_text())
    matches = [item for item in lock["models"] if item["name"] == "upscale_realesrgan_x2plus"]
    assert len(matches) == 1
    entry = matches[0]
    assert entry["path"] == "models/" + upscale.MODEL_NAME
    assert (entry["sha256"], entry["size_bytes"]) == (upscale.MODEL_SHA256, upscale.MODEL_BYTES)
    assert entry["required"] is False and entry["enabled_by_default"] is False
    assert entry["source"]["checkpoint"]["sha256"] == upscale.SOURCE_WEIGHT_SHA256



@pytest.mark.parametrize("reason", ["CPU-only", "wrong-version", "wrong-python"])
def test_prepare_never_substitutes_an_incompatible_runtime(synthetic_runtime, monkeypatch, reason):
    case = synthetic_runtime
    if reason == "CPU-only":
        case.runtime.get_available_providers = lambda: [upscale.CPU]
    elif reason == "wrong-version":
        case.runtime.__version__ = "1.30.0"
    else:
        monkeypatch.setattr(upscale.platform, "python_version_tuple", lambda: ("3", "10", "14"))
    with pytest.raises(ValueError):
        upscale.prepare(model=case.model, device_id=0, threads=2)
