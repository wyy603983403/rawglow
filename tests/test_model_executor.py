"""Bound whole-frame execution on tiny synthetic ONNX graphs, never photographs.

Real CPU Conv execution/profile checks complement adversarial runtime doubles.
Passing these contracts does not validate a restoration model or CUDA precision.
"""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from rawglow.core.float_color import srgb_profile_bytes
from onnx import TensorProto as T
from onnx import helper as h

from rawglow import model_executor as me
from rawglow import model_lane as ml
from rawglow.colab_jobs import canonical_bytes


def _graph_bytes(scale=0.5):
    weights = (np.eye(3, dtype=np.float32) * np.float32(scale)).reshape(3, 3, 1, 1)
    graph = h.make_graph(
        [h.make_node("Conv", ["rgb", "weights"], ["result"], kernel_shape=[1, 1])],
        "synthetic_rgb_contract",
        [h.make_tensor_value_info("rgb", T.FLOAT, [1, 3, "height", "width"])],
        [h.make_tensor_value_info("result", T.FLOAT, [1, 3, "height", "width"])],
        [onnx.numpy_helper.from_array(weights, "weights")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


@pytest.fixture
def case(tmp_path):
    payload = _graph_bytes()
    weight_path = tmp_path / "nafnet_denoise_sidd_w32.onnx"
    weight_path.write_bytes(payload)
    path = "models/nafnet_denoise_sidd_w32.onnx"
    candidate = ml.admit_candidate(
        "denoise_nafnet_w32",
        registry_models=[{"name": "denoise_nafnet_w32", "path": path,
                          "input_range": [0, 1], "color": "rgb"}],
        sources={"models": [{"path": path, "sha256": hashlib.sha256(payload).hexdigest(),
                             "status": "synthetic_test_only", "code_license": {"spdx": "MIT"}}]},
        models_root=tmp_path,
    )
    return SimpleNamespace(
        payload=payload, weight_path=weight_path, candidate=candidate,
        bundle=ml.lane_recipe(candidate, tile=None, overlap=0, strength=1.0),
        rgb=np.arange(60, dtype=np.float32).reshape(4, 5, 3) / np.float32(64),
        icc=srgb_profile_bytes(),
    )


def _run(case, **overrides):
    args = {"weight_path": case.weight_path, "rgb": case.rgb,
            "icc_profile": case.icc, "backend": "cpu", "cpu_budget": 2}
    args.update(overrides)
    return me.run_candidate_whole_frame(case.bundle, **args)


def _rehash(bundle):
    bundle["recipe_sha256"] = hashlib.sha256(canonical_bytes(bundle["recipe"])).hexdigest()


def test_real_cpu_conv_preserves_native_pixels_shape_and_input(case):
    before_pixels, before_recipe = case.rgb.copy(), copy.deepcopy(case.bundle)
    output, evidence = _run(case)
    np.testing.assert_array_equal(output, before_pixels * np.float32(0.5))
    np.testing.assert_array_equal(case.rgb, before_pixels)
    assert output.shape == (4, 5, 3) and output.dtype == np.dtype("float32")
    assert not np.shares_memory(output, case.rgb)
    assert case.bundle == before_recipe
    assert json.loads(json.dumps(evidence, allow_nan=False)) == evidence
    assert evidence["recipe_sha256"] == case.bundle["recipe_sha256"]
    assert evidence["weight"]["sha256"] == hashlib.sha256(case.payload).hexdigest()
    assert evidence["weight"]["bytes"] == len(case.payload)
    assert evidence["graph_precision"] == case.candidate["graph_precision"]
    assert evidence["input"]["pixel_sha256"] == hashlib.sha256(before_pixels.tobytes()).hexdigest()
    assert evidence["input"]["icc_certificate"] == ml.admit_srgb_input(case.icc)
    assert evidence["output"]["pixel_sha256"] == hashlib.sha256(output.tobytes()).hexdigest()
    execution = evidence["execution"]
    assert execution["policy"] == "whole-frame-fp32-v1"
    assert execution["layout"] == "NCHW"
    assert execution["session_providers"] == ["CPUExecutionProvider"]
    assert execution["device_verified"] is True
    assert execution["placement"]["heavy_ops_by_provider"]["CPUExecutionProvider"]["Conv"] > 0
    assert execution["session_settings"]["intra_op_threads"] == 2
    assert execution["session_settings"]["inter_op_threads"] == 1
    assert execution["runtime"]["onnxruntime"] == ort.__version__
    assert len(execution["profile_sha256"]) == 64
    assert len(evidence["run_identity"]) == 64
    assert all(value >= 0 for value in evidence["timings_seconds"].values())
    for field in ("quality_approved", "runtime_precision_verified", "tiff_exported",
                  "completion_manifest"):
        assert evidence[field] is False
    assert execution["runtime_precision_verified"] is False


def test_real_cpu_strength_blends_in_fp32_without_changing_recipe(case):
    case.bundle = ml.lane_recipe(case.candidate, tile=None, overlap=0, strength=0.25)
    output, _ = _run(case)
    np.testing.assert_array_equal(output, case.rgb * np.float32(0.875))
    assert output.dtype == np.dtype("float32")
    assert case.bundle["recipe"]["strength"] == 0.25


def test_real_cpu_accepts_noncontiguous_read_only_rgb_without_mutating(case):
    case.rgb = case.rgb[:, ::-1, :]
    case.rgb.flags.writeable = False
    original = case.rgb.copy()
    output, _ = _run(case)
    np.testing.assert_array_equal(output, original * np.float32(0.5))
    np.testing.assert_array_equal(case.rgb, original)
    assert not case.rgb.flags.writeable


@pytest.mark.parametrize("rgb", [
    np.zeros((4, 5, 3), dtype=np.float64),
    np.zeros((4, 5, 3), dtype=np.uint16),
    np.zeros((4, 5, 4), dtype=np.float32),
    np.zeros((4, 5), dtype=np.float32),
    np.zeros((0, 5, 3), dtype=np.float32),
    np.full((4, 5, 3), np.nan, dtype=np.float32),
    np.full((4, 5, 3), np.inf, dtype=np.float32),
    np.full((4, 5, 3), -0.01, dtype=np.float32),
    np.full((4, 5, 3), 1.01, dtype=np.float32),
    [[[0.0, 0.0, 0.0]]],
])
def test_invalid_pixels_fail_before_runtime(case, monkeypatch, rgb):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid input reached the ONNX runtime")
    monkeypatch.setattr(ort, "InferenceSession", unexpected)
    with pytest.raises(me.CandidateExecutionError):
        _run(case, rgb=rgb)


@pytest.mark.parametrize("profile", [None, b"", b"sRGB", "not bytes"])
def test_missing_or_invalid_icc_does_not_start_runtime(case, monkeypatch, profile):
    def unexpected(*args, **kwargs):
        pytest.fail("uncertified ICC reached the ONNX runtime")
    monkeypatch.setattr(ort, "InferenceSession", unexpected)
    with pytest.raises(me.CandidateExecutionError):
        _run(case, icc_profile=profile)


def test_dirty_recipe_hash_is_rejected(case):
    case.bundle["recipe"]["strength"] = 0.5
    with pytest.raises(me.CandidateExecutionError):
        _run(case)


@pytest.mark.parametrize("key,value", [
    ("tile", 128), ("overlap", 1), ("resolution", "half"), ("output_bits", 8),
    ("on_out_of_memory", "retry"), ("quality_approved", True), ("schema_version", 2),
    ("strength", 0.0), ("strength", 1), ("strength", 2.0),
])
def test_rehashed_recipe_still_must_match_supported_contract(case, key, value):
    case.bundle["recipe"][key] = value
    _rehash(case.bundle)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)


@pytest.mark.parametrize("field,value", [
    ("weight_sha256", "0" * 64), ("weight_bytes", 1),
    ("graph_fp32_verified", False), ("policy", "unreviewed"),
    ("runtime_precision_verified", True), ("node_count", 5000),
])
def test_rehashed_recipe_cannot_forge_graph_certificate(case, field, value):
    case.bundle["recipe"]["candidate"]["graph_precision"][field] = value
    _rehash(case.bundle)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)


def test_weight_changed_after_admission_is_rejected(case):
    case.weight_path.write_bytes(_graph_bytes(0.75))
    with pytest.raises(me.CandidateExecutionError):
        _run(case)


@pytest.mark.parametrize("cpu_budget", [0, -1, 1.0, True, None])
def test_invalid_cpu_budget_rejected(case, cpu_budget):
    with pytest.raises(me.CandidateExecutionError):
        _run(case, cpu_budget=cpu_budget)


def test_cuda_unavailable_rejects_before_session_creation(case, monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    def unexpected(*args, **kwargs):
        pytest.fail("unavailable CUDA must not construct or fall back to a CPU session")
    monkeypatch.setattr(ort, "InferenceSession", unexpected)
    with pytest.raises(me.CandidateExecutionError):
        _run(case, backend="cuda")


class _RuntimeDouble:
    """ORT-shaped fault injector, not a substitute for the real Conv tests."""

    def __init__(self, *, provider="CPUExecutionProvider", events=None, actual_options=None,
                 output_transform=None, run_error=None, metadata_transform=None,
                 profile_mode="normal", after_run=None, registered_providers=None):
        self.provider = provider
        self.registered_providers = registered_providers
        self.events = ([{"cat": "Node", "args": {"provider": provider, "op_name": "Conv"}}]
                       if events is None else events)
        self.actual_options = ({provider: {}} if actual_options is None else actual_options)
        self.output_transform = output_transform
        self.run_error = run_error
        self.metadata_transform = metadata_transform
        self.profile_mode = profile_mode
        self.after_run = after_run
        self.construct_calls = self.run_calls = self.end_calls = 0
        self.fallback_disabled = False

    def construct(self, payload, *, sess_options, providers, **kwargs):
        self.construct_calls += 1
        self.payload = payload
        self.options = sess_options
        self.requested_providers = providers
        self.kwargs = kwargs
        self.profile_path = Path(str(sess_options.profile_file_prefix) + ".json")
        return self

    def disable_fallback(self):
        self.fallback_disabled = True

    def get_providers(self):
        return ([self.provider] if self.registered_providers is None
                else list(self.registered_providers))

    def get_provider_options(self):
        return copy.deepcopy(self.actual_options)

    def get_session_options(self):
        return self.options

    def _metadata(self, direction):
        value = SimpleNamespace(name="rgb" if direction == "input" else "result",
                                type="tensor(float)", shape=[1, 3, "h", "w"])
        values = [value]
        return (values if self.metadata_transform is None
                else self.metadata_transform(direction, values))

    def get_inputs(self):
        return self._metadata("input")

    def get_outputs(self):
        return self._metadata("output")

    def run(self, output_names, feed):
        self.run_calls += 1
        assert self.fallback_disabled
        assert self.kwargs["enable_fallback"] is False
        assert self.kwargs["read_config_from_model"] is False
        assert output_names == ["result"] and list(feed) == ["rgb"]
        if self.run_error is not None:
            raise self.run_error
        tensor = next(iter(feed.values()))
        output = tensor * np.float32(0.5)
        outputs = [output] if self.output_transform is None else self.output_transform(output)
        if self.after_run:
            self.after_run(self)
        return outputs

    def end_profiling(self):
        self.end_calls += 1
        if self.profile_mode == "error":
            raise RuntimeError("synthetic profiling failure")
        if self.profile_mode == "missing":
            return str(self.profile_path)
        text = "invalid JSON" if self.profile_mode == "invalid" else json.dumps(self.events)
        self.profile_path.write_text(text, encoding="utf-8")
        return str(self.profile_path)


def _use_double(monkeypatch, double, *, available=None):
    monkeypatch.setattr(ort, "InferenceSession", double.construct)
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: available or [double.provider])
    return double


def test_same_model_snapshot_is_audited_and_passed_to_runtime_once(case, monkeypatch):
    double = _use_double(monkeypatch, _RuntimeDouble())
    original_audit, captured = me.audit_onnx_fp32, []
    def audit_and_replace_path(payload, **kwargs):
        captured.append(payload)
        result = original_audit(payload, **kwargs)
        case.weight_path.write_bytes(_graph_bytes(0.75))
        return result
    monkeypatch.setattr(me, "audit_onnx_fp32", audit_and_replace_path)
    output, evidence = _run(case)
    assert captured == [case.payload]
    assert double.payload is captured[0]
    assert double.construct_calls == double.run_calls == double.end_calls == 1
    assert double.kwargs["enable_fallback"] is False
    assert double.kwargs["read_config_from_model"] is False
    assert not double.profile_path.parent.exists()
    assert evidence["weight"]["sha256"] == hashlib.sha256(case.payload).hexdigest()
    np.testing.assert_array_equal(output, case.rgb * np.float32(0.5))


@pytest.mark.parametrize("version", ["1.16.3", "1.22.1", "1.23.1", "2.0.0", "unknown",
                                     "1.23.2.dev1"])
def test_unaudited_runtime_version_rejected_before_constructor(case, monkeypatch, version):
    double = _use_double(monkeypatch, _RuntimeDouble())
    monkeypatch.setattr(ort, "__version__", version)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.construct_calls == double.run_calls == 0


def test_constructor_failure_is_not_retried(case, monkeypatch):
    attempts = []
    def constructor(*args, **kwargs):
        attempts.append(kwargs)
        raise RuntimeError("synthetic initialization failure")
    monkeypatch.setattr(ort, "InferenceSession", constructor)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert len(attempts) == 1
    assert attempts[0]["enable_fallback"] is False


def test_cuda_constructor_that_returns_cpu_is_rejected_before_run(case, monkeypatch):
    double = _use_double(monkeypatch, _RuntimeDouble(),
                         available=["CUDAExecutionProvider", "CPUExecutionProvider"])
    with pytest.raises(me.CandidateExecutionError):
        _run(case, backend="cuda")
    assert double.run_calls == 0 and double.end_calls == 1
    assert not double.profile_path.parent.exists()


@pytest.mark.parametrize("registered", [
    ["CUDAExecutionProvider"],
    ["CUDAExecutionProvider", "CPUExecutionProvider"],
])
def test_cuda_registration_preserves_no_fallback_and_actual_execution(case, monkeypatch, registered):
    options = {"CUDAExecutionProvider": {"device_id": "2", "use_tf32": "0"}}
    if "CPUExecutionProvider" in registered:
        options["CPUExecutionProvider"] = {}
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider", registered_providers=registered,
        actual_options=options))
    output, evidence = _run(case, backend="cuda", device_id=2)
    np.testing.assert_array_equal(output, case.rgb * np.float32(0.5))
    execution = evidence["execution"]
    assert execution["session_providers"] == registered
    assert execution["actual_provider_options"] == options
    assert execution["placement"]["nodes_by_provider"] == {"CUDAExecutionProvider": 1}
    assert execution["device_verified"] is True
    assert execution["session_settings"]["cpu_ep_fallback_disabled"] is True
    assert execution["session_settings"]["python_provider_fallback"] is False
    assert double.options.get_session_config_entry("session.disable_cpu_ep_fallback") == "1"
    assert double.requested_providers == [
        ("CUDAExecutionProvider", {"device_id": "2", "use_tf32": "0"})]
    assert double.construct_calls == double.run_calls == double.end_calls == 1
    assert evidence["quality_approved"] is False


@pytest.mark.parametrize("registered", [
    [],
    ["CPUExecutionProvider"],
    ["CPUExecutionProvider", "CUDAExecutionProvider"],
    ["CUDAExecutionProvider", "CPUExecutionProvider", "CPUExecutionProvider"],
    ["CUDAExecutionProvider", "UnknownExecutionProvider"],
    ["CUDAExecutionProvider", "CPUExecutionProvider", "UnknownExecutionProvider"],
])
def test_unexpected_cuda_registration_is_rejected_before_run(case, monkeypatch, registered):
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider", registered_providers=registered,
        actual_options={"CUDAExecutionProvider": {"device_id": "0", "use_tf32": "0"}}))
    with pytest.raises(me.CandidateExecutionError, match="actual session providers"):
        _run(case, backend="cuda")
    assert double.construct_calls == double.end_calls == 1 and double.run_calls == 0


@pytest.mark.parametrize("registered", [
    ["CPUExecutionProvider", "CUDAExecutionProvider"],
    ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ["CPUExecutionProvider", "CPUExecutionProvider"],
    ["UnknownExecutionProvider"],
])
def test_cpu_registration_still_requires_only_cpu(case, monkeypatch, registered):
    double = _use_double(monkeypatch, _RuntimeDouble(registered_providers=registered))
    with pytest.raises(me.CandidateExecutionError, match="actual session providers"):
        _run(case)
    assert double.construct_calls == double.end_calls == 1 and double.run_calls == 0


@pytest.mark.parametrize("off_device", ["CPUExecutionProvider", "UnknownExecutionProvider"])
def test_implicit_cpu_registration_does_not_allow_off_device_nodes(case, monkeypatch, off_device):
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider",
        registered_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        actual_options={"CUDAExecutionProvider": {"device_id": "0", "use_tf32": "0"}},
        events=[{"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"}},
                {"cat": "Node", "args": {"provider": off_device, "op_name": "Identity"}}]))
    with pytest.raises(me.CandidateExecutionError, match="nodes executed on another device"):
        _run(case, backend="cuda")
    assert double.construct_calls == double.run_calls == double.end_calls == 1


def test_implicit_cpu_registration_must_stay_stable_during_inference(case, monkeypatch):
    def remove_registered_cpu(double):
        double.registered_providers.pop()
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider",
        registered_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        actual_options={"CUDAExecutionProvider": {"device_id": "0", "use_tf32": "0"}},
        after_run=remove_registered_cpu))
    with pytest.raises(me.CandidateExecutionError, match="actual providers or options changed"):
        _run(case, backend="cuda")
    assert double.construct_calls == double.run_calls == double.end_calls == 1


@pytest.mark.parametrize("options", [
    {"device_id": "0", "use_tf32": "1"},
    {"device_id": "1", "use_tf32": "0"},
    {"device_id": "0"},
])
def test_wrong_actual_cuda_options_reject_before_run(case, monkeypatch, options):
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider", actual_options={"CUDAExecutionProvider": options}))
    with pytest.raises(me.CandidateExecutionError):
        _run(case, backend="cuda")
    assert double.run_calls == 0


@pytest.mark.parametrize("change", ["provider", "tf32"])
def test_runtime_device_configuration_changes_after_run_are_rejected(case, monkeypatch, change):
    def alter_runtime(double):
        if change == "provider":
            double.provider = "CPUExecutionProvider"
        else:
            double.actual_options["CUDAExecutionProvider"]["use_tf32"] = "1"
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider",
        actual_options={"CUDAExecutionProvider": {"device_id": "0", "use_tf32": "0"}},
        after_run=alter_runtime))
    with pytest.raises(me.CandidateExecutionError):
        _run(case, backend="cuda")
    assert double.run_calls == 1


@pytest.mark.parametrize("events", [
    [],
    [{"cat": "Node", "args": {"provider": "CPUExecutionProvider", "op_name": "Identity"}}],
    [{"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"}}],
    [{"cat": "Node", "args": {"provider": "CPUExecutionProvider", "op_name": "Conv"}},
     {"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Identity"}}],
    [{"cat": "Node", "args": "malformed"}],
])
def test_profile_must_prove_actual_node_placement(case, monkeypatch, events):
    double = _use_double(monkeypatch, _RuntimeDouble(events=events))
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.run_calls == double.end_calls == 1
    assert not double.profile_path.parent.exists()


@pytest.mark.parametrize("mode", ["missing", "invalid", "error"])
def test_missing_or_broken_profile_is_failure_and_private_files_cleaned(case, monkeypatch, mode):
    double = _use_double(monkeypatch, _RuntimeDouble(profile_mode=mode))
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.run_calls == double.end_calls == 1
    assert not double.profile_path.parent.exists()


@pytest.mark.parametrize("transform", [
    lambda output: [], lambda output: [output, output],
    lambda output: [output.astype(np.float64)],
    lambda output: [output[:, :, :, :-1]],
    lambda output: [np.full_like(output, np.nan)],
    lambda output: [np.full_like(output, np.inf)],
    lambda output: [np.full_like(output, -0.01)],
    lambda output: [np.full_like(output, 1.01)],
])
def test_actual_output_never_silently_casts_clips_or_resizes(case, monkeypatch, transform):
    double = _use_double(monkeypatch, _RuntimeDouble(output_transform=transform))
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.run_calls == double.end_calls == 1
    assert not double.profile_path.parent.exists()


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("field,value", [("type", "tensor(float16)"),
                                         ("type", "sparse_tensor(float)"),
                                         ("shape", [1, 3, 8, 8]),
                                         ("shape", [1, 3, "h"]), ("name", "")])
def test_metadata_must_match_native_float_rgb(case, monkeypatch, direction, field, value):
    def change_metadata(actual_direction, values):
        if actual_direction == direction:
            setattr(values[0], field, value)
        return values
    double = _use_double(monkeypatch, _RuntimeDouble(metadata_transform=change_metadata))
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.run_calls == 0


def test_out_of_memory_does_not_retry_or_reduce_quality(case, monkeypatch):
    double = _use_double(monkeypatch, _RuntimeDouble(run_error=MemoryError("synthetic OOM")))
    before = copy.deepcopy(case.bundle)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.construct_calls == double.run_calls == double.end_calls == 1
    assert not double.profile_path.parent.exists()
    assert case.bundle == before


def test_identity_binds_actual_pixels_and_runtime_configuration(case, monkeypatch):
    _use_double(monkeypatch, _RuntimeDouble())
    _, first = _run(case)
    _, same = _run(case)
    assert first["run_identity"] == same["run_identity"]
    different_pixels = case.rgb.copy()
    different_pixels[0, 0, 0] = np.float32(0.25)
    _, pixels_changed = _run(case, rgb=different_pixels)
    _, budget_changed = _run(case, cpu_budget=1)
    assert len({first["run_identity"], pixels_changed["run_identity"],
                budget_changed["run_identity"]}) == 3


def test_recipe_and_input_are_frozen_before_runtime_callback(case, monkeypatch):
    original_pixels = case.rgb.copy()
    original_sha = case.bundle["recipe_sha256"]
    double = _RuntimeDouble()
    construct = double.construct
    def mutate_caller_values(*args, **kwargs):
        case.rgb[:] = 1.0
        case.bundle["recipe"]["strength"] = 0.1
        return construct(*args, **kwargs)
    _use_double(monkeypatch, double)
    monkeypatch.setattr(ort, "InferenceSession", mutate_caller_values)
    output, evidence = _run(case)
    np.testing.assert_array_equal(output, original_pixels * np.float32(0.5))
    assert evidence["recipe_sha256"] == original_sha
    assert evidence["input"]["pixel_sha256"] == hashlib.sha256(original_pixels.tobytes()).hexdigest()


@pytest.mark.parametrize("field,value", [("intra_op_num_threads", 0),
                                         ("inter_op_num_threads", 3),
                                         ("execution_mode", ort.ExecutionMode.ORT_PARALLEL),
                                         ("graph_optimization_level",
                                          ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
                                         ("enable_profiling", False)])
def test_actual_session_settings_must_honor_verified_request(case, monkeypatch, field, value):
    double = _use_double(monkeypatch, _RuntimeDouble())
    def changed_options():
        setattr(double.options, field, value)
        return double.options
    monkeypatch.setattr(double, "get_session_options", changed_options)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.run_calls == 0 and double.end_calls == 1
    assert not double.profile_path.parent.exists()


def test_cuda_session_with_cpu_fallback_enabled_is_rejected(case, monkeypatch):
    double = _use_double(monkeypatch, _RuntimeDouble(
        provider="CUDAExecutionProvider",
        actual_options={"CUDAExecutionProvider": {"device_id": "0", "use_tf32": "0"}}))
    def changed_options():
        double.options.add_session_config_entry("session.disable_cpu_ep_fallback", "0")
        return double.options
    monkeypatch.setattr(double, "get_session_options", changed_options)
    with pytest.raises(me.CandidateExecutionError):
        _run(case, backend="cuda")
    assert double.run_calls == 0


@pytest.mark.parametrize("symlink", [False, True])
def test_profile_cannot_escape_its_private_directory(case, monkeypatch, tmp_path, symlink):
    double = _use_double(monkeypatch, _RuntimeDouble())
    outside = tmp_path / "outside-profile.json"
    outside.write_text(json.dumps(double.events), encoding="utf-8")
    original = outside.read_bytes()
    def escaped_profile():
        double.end_calls += 1
        if symlink:
            double.profile_path.symlink_to(outside)
            return str(double.profile_path)
        return str(outside)
    monkeypatch.setattr(double, "end_profiling", escaped_profile)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert double.run_calls == double.end_calls == 1
    assert not double.profile_path.parent.exists()
    assert outside.read_bytes() == original


def test_identity_binds_actual_icc_bytes_not_just_shared_encoding(case, monkeypatch):
    _use_double(monkeypatch, _RuntimeDouble())
    _, first = _run(case)
    alternate = bytearray(case.icc)
    # ICC profile ID is metadata, independent of the certified colour tags.
    alternate[84:100] = b"\x01" * 16
    _, second = _run(case, icc_profile=bytes(alternate))
    assert first["input"]["icc_certificate"]["encoding_sha256"] == (
        second["input"]["icc_certificate"]["encoding_sha256"])
    assert first["input"]["icc_certificate"]["profile_sha256"] != (
        second["input"]["icc_certificate"]["profile_sha256"])
    assert first["run_identity"] != second["run_identity"]


def test_real_cpu_identity_binds_weight_snapshot_and_strength(case):
    _, original = _run(case)
    case.bundle = ml.lane_recipe(case.candidate, tile=None, overlap=0, strength=0.5)
    _, weaker = _run(case)
    payload = _graph_bytes(0.75)
    case.weight_path.write_bytes(payload)
    candidate = copy.deepcopy(case.candidate)
    candidate["weight"].update(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    candidate["graph_precision"] = me.audit_onnx_fp32(
        payload, expected_sha256=candidate["weight"]["sha256"])
    case.bundle = ml.lane_recipe(candidate, tile=None, overlap=0, strength=1.0)
    output, changed_model = _run(case)
    np.testing.assert_array_equal(output, case.rgb * np.float32(0.75))
    assert len({original["run_identity"], weaker["run_identity"],
                changed_model["run_identity"]}) == 3


def test_real_cpu_out_of_range_model_is_rejected_without_clipping(case):
    payload = _graph_bytes(2.0)
    case.weight_path.write_bytes(payload)
    candidate = copy.deepcopy(case.candidate)
    candidate["weight"].update(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    candidate["graph_precision"] = me.audit_onnx_fp32(
        payload, expected_sha256=candidate["weight"]["sha256"])
    case.bundle = ml.lane_recipe(candidate, tile=None, overlap=0, strength=1.0)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)


def test_copy_allocation_failure_does_not_start_or_retry_runtime(case, monkeypatch):
    double = _use_double(monkeypatch, _RuntimeDouble())
    attempts = []
    def out_of_memory(*args, **kwargs):
        attempts.append(None)
        raise MemoryError("synthetic image-copy failure")
    monkeypatch.setattr(np, "array", out_of_memory)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert len(attempts) == 1
    assert double.construct_calls == double.run_calls == 0


@pytest.mark.parametrize("declared_shape", [[1, "height", "width", 3],
                                           ["batch", "a", "b", "c"]])
def test_real_nhwc_graph_with_ambiguous_channel_axis_is_rejected_before_inference(
        case, monkeypatch, declared_shape):
    scales = np.array([0.25, 0.5, 0.75], dtype=np.float32)
    weights = np.diag(scales).reshape(3, 3, 1, 1)
    graph = h.make_graph(
        [h.make_node("Transpose", ["rgb"], ["nchw"], perm=[0, 3, 1, 2]),
         h.make_node("Conv", ["nchw", "weights"], ["adjusted"], kernel_shape=[1, 1]),
         h.make_node("Transpose", ["adjusted"], ["result"], perm=[0, 2, 3, 1])],
        "synthetic_nhwc_wrong_axis_contract",
        [h.make_tensor_value_info("rgb", T.FLOAT, declared_shape)],
        [h.make_tensor_value_info("result", T.FLOAT, declared_shape)],
        [onnx.numpy_helper.from_array(weights, "weights")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    payload = model.SerializeToString()
    case.weight_path.write_bytes(payload)
    path = "models/nafnet_denoise_sidd_w32.onnx"
    candidate = ml.admit_candidate(
        "denoise_nafnet_w32",
        registry_models=[{"name": "denoise_nafnet_w32", "path": path,
                          "input_range": [0, 1], "color": "rgb"}],
        sources={"models": [{"path": path, "sha256": hashlib.sha256(payload).hexdigest(),
                             "status": "synthetic_test_only", "code_license": {"spdx": "MIT"}}]},
        models_root=case.weight_path.parent,
    )
    assert candidate["graph_precision"]["graph_fp32_verified"] is True
    case.bundle = ml.lane_recipe(candidate, tile=None, overlap=0, strength=1.0)
    case.rgb = np.arange(18, dtype=np.float32).reshape(2, 3, 3) / np.float32(32)
    tensor = np.ascontiguousarray(case.rgb.transpose(2, 0, 1)[None])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    real_constructor = ort.InferenceSession
    direct = real_constructor(payload, sess_options=options, providers=["CPUExecutionProvider"],
                              enable_fallback=False, read_config_from_model=False)
    wrong = direct.run(["result"], {"rgb": tensor})[0]
    assert wrong.shape == tensor.shape
    # With source width 3, shape alone cannot reveal that the graph scaled
    # spatial columns instead of the three RGB colour channels.
    assert not np.array_equal(wrong[0].transpose(1, 2, 0), case.rgb * scales)
    constructed, inference_calls = [], []
    def observed_constructor(*args, **kwargs):
        session = real_constructor(*args, **kwargs)
        actual_run = session.run
        def observed_run(*run_args, **run_kwargs):
            inference_calls.append(None)
            return actual_run(*run_args, **run_kwargs)
        session.run = observed_run
        constructed.append(session)
        return session
    monkeypatch.setattr(ort, "InferenceSession", observed_constructor)
    with pytest.raises(me.CandidateExecutionError):
        _run(case)
    assert len(constructed) == 1
    assert inference_calls == []
