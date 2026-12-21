"""AI candidate lane contracts with tiny ONNX graphs and ORT-shaped traces.

No ONNX Runtime, GPU or downloaded weight is used here. The profile events follow the
shape of ORT ``enable_profiling`` output (``cat == "Node"``, ``args.provider``,
``args.op_name``); that shape must still be confirmed on a real runtime.
"""

import hashlib
import io
import struct
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from rawglow import model_lane as ml

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = helper.make_model(helper.make_graph(
    [helper.make_node("Identity", ["input"], ["output"])], "synthetic-fp32",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
), opset_imports=[helper.make_opsetid("", 18)], ir_version=10).SerializeToString()


def _catalog(tmp_path, *, sha=True, licence=True, path="models/nafnet_denoise_sidd_w32.onnx"):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / Path(path).name).write_bytes(WEIGHT)
    entry = {"path": path, "status": "server_provenance_recorded",
             "sha256": hashlib.sha256(WEIGHT).hexdigest() if sha else None,
             "upstream_url": "https://github.com/megvii-research/NAFNet"}
    if licence:
        entry["code_license"] = {"spdx": "MIT"}
    registry = [{"name": "denoise_nafnet_w32", "path": path, "input_range": [0, 1],
                 "color": "rgb"}]
    return registry, {"models": [entry]}, models


def test_admitted_candidate_binds_actual_weight_hash(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    record = ml.admit_candidate("denoise_nafnet_w32", registry_models=registry,
                                sources=sources, models_root=models)
    assert record["weight"]["sha256"] == hashlib.sha256(WEIGHT).hexdigest()
    assert record["precision"] == "fp32" and record["weight"]["weight_terms_verified"] is False
    assert record["input_encoding"] == "srgb_encoded_float32_0_1"
    proof = record["graph_precision"]
    assert proof["graph_fp32_verified"] is True
    assert proof["weight_sha256"] == record["weight"]["sha256"]
    assert proof["weight_bytes"] == record["weight"]["bytes"] == len(WEIGHT)
    assert proof["runtime_precision_verified"] is False
    recipe = ml.lane_recipe(record, tile=512, overlap=32, strength=1.0)
    assert recipe["recipe"]["candidate"]["graph_precision"] == proof


def test_matching_hash_and_fp32_filename_do_not_admit_hidden_fp16(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    graph = onnx.load_model_from_string(WEIGHT)
    del graph.graph.node[:]
    graph.graph.node.extend([
        helper.make_node("Cast", ["input"], ["half"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["half"], ["output"], to=TensorProto.FLOAT),
    ])
    payload = graph.SerializeToString()
    (models / "nafnet_denoise_sidd_w32.onnx").write_bytes(payload)
    sources["models"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ml.CandidateRejected, match="graph precision rejected"):
        ml.admit_candidate("denoise_nafnet_w32", registry_models=registry,
                           sources=sources, models_root=models)


def test_matching_hash_cannot_admit_arbitrary_non_model_bytes(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    payload = b"not an ONNX model"
    (models / "nafnet_denoise_sidd_w32.onnx").write_bytes(payload)
    sources["models"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ml.CandidateRejected, match="graph precision rejected"):
        ml.admit_candidate("denoise_nafnet_w32", registry_models=registry,
                           sources=sources, models_root=models)


def test_admission_evidence_does_not_follow_later_weight_mutation(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    args = {"registry_models": registry, "sources": sources, "models_root": models}
    admitted = ml.admit_candidate("denoise_nafnet_w32", **args)
    (models / "nafnet_denoise_sidd_w32.onnx").write_bytes(WEIGHT + b"changed")
    assert admitted["graph_precision"]["weight_sha256"] == hashlib.sha256(WEIGHT).hexdigest()
    with pytest.raises(ml.CandidateRejected, match="SHA256 differs"):
        ml.admit_candidate("denoise_nafnet_w32", **args)


def test_multiple_float_inputs_are_not_a_single_image_candidate(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    graph = onnx.load_model_from_string(WEIGHT)
    graph.graph.input.append(helper.make_tensor_value_info(
        "extra", TensorProto.FLOAT, [1, 3, "h", "w"]))
    payload = graph.SerializeToString()
    (models / "nafnet_denoise_sidd_w32.onnx").write_bytes(payload)
    sources["models"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ml.CandidateRejected, match="one actual FLOAT"):
        ml.admit_candidate("denoise_nafnet_w32", registry_models=registry,
                           sources=sources, models_root=models)


@pytest.mark.parametrize("kwargs, message", [
    ({"sha": False}, "no recorded SHA256"),
    ({"licence": False}, "licence not recorded"),
])
def test_missing_provenance_rejects(tmp_path, kwargs, message):
    registry, sources, models = _catalog(tmp_path, **kwargs)
    with pytest.raises(ml.CandidateRejected, match=message):
        ml.admit_candidate("denoise_nafnet_w32", registry_models=registry, sources=sources,
                           models_root=models)


def test_tampered_weight_rejects(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    (models / "nafnet_denoise_sidd_w32.onnx").write_bytes(WEIGHT + b"!")
    with pytest.raises(ml.CandidateRejected, match="differs"):
        ml.admit_candidate("denoise_nafnet_w32", registry_models=registry, sources=sources,
                           models_root=models)


@pytest.mark.parametrize("precision", ["fp16", "bf16", "tf32"])
@pytest.mark.parametrize("reference", [None, "a" * 64, "not-a-completed-job"])
def test_reduced_precision_rejects_without_reference_and_graph_verification(
        tmp_path, precision, reference):
    registry, sources, models = _catalog(tmp_path)
    args = {"registry_models": registry, "sources": sources, "models_root": models}
    with pytest.raises(ml.CandidateRejected, match="FP32 reference records.*in-graph"):
        ml.admit_candidate("denoise_nafnet_w32", precision=precision,
                           fp32_reference_job=reference, **args)


@pytest.mark.parametrize("precision", ["FP32", "int8", "", None, 32, ["fp32"]])
def test_unknown_precision_rejects_at_admission_and_session(tmp_path, precision):
    registry, sources, models = _catalog(tmp_path)
    with pytest.raises(ml.CandidateRejected, match="unknown precision"):
        ml.admit_candidate("denoise_nafnet_w32", precision=precision,
                           registry_models=registry, sources=sources, models_root=models)
    for backend in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="unknown precision"):
            ml.session_options(backend, precision)


def test_recipe_is_device_agnostic_and_identity_separates_devices(tmp_path):
    registry, sources, models = _catalog(tmp_path)
    candidate = ml.admit_candidate("denoise_nafnet_w32", registry_models=registry,
                                   sources=sources, models_root=models)
    recipe = ml.lane_recipe(candidate, tile=512, overlap=32, strength=1.0)
    assert recipe["recipe"]["on_out_of_memory"] == "fail"
    assert recipe["recipe"]["resolution"] == "native"
    assert "backend" not in recipe["recipe"]
    runs = {}
    for backend in ("cpu", "cuda"):
        _, options = ml.session_options(backend, "fp32")
        runs[backend] = ml.lane_identity(recipe, {
            "backend": backend, "expected_provider": ml.EXPECTED_PROVIDER[backend],
            "requested_provider_options": options, "runtime": {"onnxruntime": "x"}})
    assert runs["cpu"] != runs["cuda"]
    with pytest.raises(ValueError):
        ml.lane_recipe(candidate, tile=32, overlap=0, strength=1.0)
    with pytest.raises(ValueError):
        ml.lane_recipe(candidate, tile=128, overlap=64, strength=1.0)
    with pytest.raises(ValueError):
        ml.lane_recipe(candidate, tile=None, overlap=0, strength=float("nan"))


def test_fp32_cuda_options_disable_tf32_and_have_no_cpu_fallback():
    providers, options = ml.session_options("cuda", "fp32")
    assert providers == [("CUDAExecutionProvider", options)] and options["use_tf32"] == "0"
    assert ml.session_options("cuda", "fp32", device_id=2)[1]["device_id"] == "2"
    assert ml.session_options("cpu", "fp32") == (["CPUExecutionProvider"], {})


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("precision", ["fp16", "bf16", "tf32"])
def test_session_cannot_claim_unverified_precision(backend, precision):
    with pytest.raises(ValueError, match="reference records.*in-graph"):
        ml.session_options(backend, precision)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("device_id", [-1, True, False, "0", 0.0, None, float("nan")])
def test_session_rejects_invalid_device_id(backend, device_id):
    with pytest.raises(ValueError, match="device_id"):
        ml.session_options(backend, "fp32", device_id=device_id)


def _identity_execution():
    return {"backend": "cpu", "expected_provider": "CPUExecutionProvider",
            "requested_provider_options": {}, "runtime": {"onnxruntime": "synthetic"}}


def test_recipe_snapshots_nested_candidate_and_rejects_post_hash_mutation():
    candidate = {"weight": {"sha256": "a" * 64, "checkpoint_urls": ["https://example.test/model"]},
                 "precision": "fp32"}
    recipe = ml.lane_recipe(candidate, tile=None, overlap=0, strength=1.0)
    identity = ml.lane_identity(recipe, _identity_execution())
    candidate["weight"]["checkpoint_urls"].append("https://example.test/changed")
    candidate["weight"]["sha256"] = "b" * 64
    assert recipe["recipe"]["candidate"]["weight"]["sha256"] == "a" * 64
    assert len(recipe["recipe"]["candidate"]["weight"]["checkpoint_urls"]) == 1
    assert ml.lane_identity(recipe, _identity_execution()) == identity
    recipe["recipe"]["strength"] = 0.5
    with pytest.raises(ValueError, match="does not match"):
        ml.lane_identity(recipe, _identity_execution())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), (1, 2), {1: "ambiguous"},
                                    {"nested": {False: "ambiguous"}}, object()])
def test_recipe_rejects_noncanonical_json(value):
    with pytest.raises(ValueError, match="JSON"):
        ml.lane_recipe({"metadata": value}, tile=None, overlap=0, strength=1.0)


def test_identity_recomputes_recipe_hash_and_accepts_only_unchanged_content():
    recipe = ml.lane_recipe({"precision": "fp32"}, tile=512, overlap=32, strength=1.0)
    identity = ml.lane_identity(recipe, _identity_execution())
    # Object key order is not a content change, but changing its digest is.
    recipe["recipe"] = dict(reversed(list(recipe["recipe"].items())))
    assert ml.lane_identity(recipe, _identity_execution()) == identity
    recipe["recipe_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="does not match"):
        ml.lane_identity(recipe, _identity_execution())
    with pytest.raises(ValueError, match="content and SHA256"):
        ml.lane_identity({"recipe_sha256": "f" * 64}, _identity_execution())


@pytest.mark.parametrize("producer", ["lcms", "darktable"])
def test_input_icc_admission_certifies_actual_srgb_encoding(producer):
    from rawglow.core.float_color import _darktable_srgb_reference, srgb_profile_bytes

    profile = srgb_profile_bytes() if producer == "lcms" else _darktable_srgb_reference()
    before = bytes(profile)
    certificate = ml.admit_srgb_input(profile)
    assert certificate["profile_sha256"] == hashlib.sha256(profile).hexdigest()
    assert certificate["description_used"] is False
    assert certificate["pixel_conversion"] is False
    assert certificate["model_quality_approved"] is False
    assert profile == before


@pytest.mark.parametrize("linear,wide", [(True, False), (False, True), (True, True)])
def test_srgb_label_cannot_admit_linear_or_wide_gamut_input(linear, wide):
    from rawglow.core.float_color import srgb_profile_bytes, validate_rgb_profile
    from PIL import ImageCms

    profile = bytearray(srgb_profile_bytes())
    # Keep the genuine producer's sRGB description, while changing the actual
    # tone curves and/or D50-adapted Rec.2020 colour primaries in its ICC.
    matrix = np.array([[.673459, .165661, .125100], [.279033, .675338, .045628],
                       [-.001931, .029979, .797162]])
    for position in range(132, 132 + 12 * int.from_bytes(profile[128:132], "big"), 12):
        tag, offset, _ = struct.unpack_from(">4sII", profile, position)
        if linear and tag in (b"rTRC", b"gTRC", b"bTRC"):
            profile[offset:offset + 12] = b"curv" + bytes(8)
            struct.pack_into(">I", profile, position + 8, 12)
        if wide and tag in (b"rXYZ", b"gXYZ", b"bXYZ"):
            column = (b"rXYZ", b"gXYZ", b"bXYZ").index(tag)
            struct.pack_into(">iii", profile, offset + 8,
                             *(round(value * 65536) for value in matrix[:, column]))
    profile = validate_rgb_profile(bytes(profile))
    assert "srgb" in ImageCms.getProfileDescription(
        ImageCms.ImageCmsProfile(io.BytesIO(profile))).lower()
    with pytest.raises(ml.CandidateRejected, match="not a supported sRGB-encoded"):
        ml.admit_srgb_input(profile)


@pytest.mark.parametrize("profile", [None, b"", b"not an ICC profile"])
def test_input_icc_requires_a_valid_embedded_profile(profile):
    with pytest.raises(ml.CandidateRejected, match="valid sRGB-encoded"):
        ml.admit_srgb_input(profile)


def _events(*placements):
    return [{"cat": "Node", "name": f"n{i}", "args": {"provider": provider, "op_name": op}}
            for i, (provider, op) in enumerate(placements)] + [{"cat": "Session", "args": {}}]


def _record(events, actual_tf32="0", backend="cuda"):
    requested = ml.session_options(backend, "fp32")[1]
    actual = {"CUDAExecutionProvider": {"use_tf32": actual_tf32}} if backend == "cuda" else {}
    return ml.execution_record(backend, session_providers=["CUDAExecutionProvider",
                                                           "CPUExecutionProvider"],
                               requested_options=requested, actual_options=actual,
                               profile_events=events, runtime={"onnxruntime": "synthetic"})


def test_provider_list_alone_is_not_device_proof():
    record = _record([])
    assert record["device_verified"] is False
    with pytest.raises(RuntimeError, match="not proven"):
        ml.require_device(record)


def test_heavy_op_fallback_to_cpu_fails_cuda_claim():
    events = _events(("CUDAExecutionProvider", "Conv"), ("CPUExecutionProvider", "Conv"),
                     ("CPUExecutionProvider", "Shape"))
    record = _record(events)
    assert record["heavy_ops_off_device"] == {"CPUExecutionProvider": {"Conv": 1}}
    assert record["device_verified"] is False


def test_all_heavy_ops_on_cuda_verifies_and_shape_ops_are_reported():
    events = _events(("CUDAExecutionProvider", "Conv"), ("CUDAExecutionProvider", "MatMul"),
                     ("CPUExecutionProvider", "Shape"))
    record = _record(events)
    assert record["device_verified"] is True
    assert record["placement"]["nodes_by_provider"] == {"CUDAExecutionProvider": 2,
                                                        "CPUExecutionProvider": 1}
    ml.require_device(record)


def test_tf32_left_on_by_runtime_invalidates_fp32_claim():
    record = _record(_events(("CUDAExecutionProvider", "Conv")), actual_tf32="1")
    assert record["device_verified"] is False


def test_cpu_backend_verification():
    record = _record(_events(("CPUExecutionProvider", "Conv")), backend="cpu")
    assert record["device_verified"] is True and record["quality_approved"] is False


def test_compare_to_reference_never_resamples():
    reference = np.zeros((4, 5, 3), dtype=np.uint16)
    same = ml.compare_to_reference(reference, reference.copy())
    assert same["identical"] is True and same["psnr_db"] is None
    changed = reference.copy()
    changed[0, 0, 0] = 655
    result = ml.compare_to_reference(reference, changed)
    assert result["max_abs"] == pytest.approx(655 / 65535)
    assert result["visual_review_required"] is True
    with pytest.raises(ValueError, match="native shape"):
        ml.compare_to_reference(reference, np.zeros((4, 4, 3), dtype=np.uint16))
    with pytest.raises(ValueError, match="dtype"):
        ml.compare_to_reference(reference, reference.astype(np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_float_reference_comparison(dtype):
    reference = np.zeros((2, 3, 3), dtype=dtype)
    candidate = reference.copy()
    candidate[0, 0, 0] = 0.25
    result = ml.compare_to_reference(reference, candidate)
    assert result["max_abs"] == 0.25
    assert result["psnr_db"] == pytest.approx(10 * np.log10(18 / (0.25 ** 2)))
    assert result["visual_review_required"] is True


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", ["reference", "candidate"])
def test_nonfinite_output_cannot_produce_comparison_metrics(value, side):
    outputs = {name: np.zeros((2, 3, 3), dtype=np.float32)
               for name in ("reference", "candidate")}
    outputs[side][0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        ml.compare_to_reference(**outputs)


@pytest.mark.parametrize("shape", [(0, 2, 3), (2, 0, 3), (2, 3), (2, 2, 1), (2, 2, 4),
                                   (1, 2, 2, 3), ()])
def test_empty_or_non_rgb_output_rejects(shape):
    image = np.zeros(shape, dtype=np.uint16)
    with pytest.raises(ValueError, match="nonempty HxWx3 RGB"):
        ml.compare_to_reference(image, image)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int64, np.float16, np.complex64,
                                   bool, object, "U1"])
def test_unsupported_output_dtype_rejects(dtype):
    image = np.zeros((2, 3, 3), dtype=dtype)
    with pytest.raises(ValueError, match="supported output dtype"):
        ml.compare_to_reference(image, image)


@pytest.mark.parametrize("value", [-0.001, 1.001, np.finfo(np.float64).max])
def test_float_output_requires_normalized_image_range(value):
    image = np.zeros((2, 3, 3), dtype=np.float64)
    image[0, 0, 0] = value
    with pytest.raises(ValueError, match="normalized"):
        ml.compare_to_reference(image, image)
