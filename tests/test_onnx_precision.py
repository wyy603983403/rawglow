"""In-memory ONNX graph evidence; no external model or photograph is used.

The tiny CPU convolution below is actual ONNX Runtime inference. It is not a
real restoration-model quality check or evidence of CUDA arithmetic precision.
"""

import builtins
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto as T
from onnx import helper as h

from rawglow.onnx_precision import PrecisionAuditRejected, audit_onnx_fp32


def _value(name, dtype=T.FLOAT, shape=(1,)):
    return h.make_tensor_value_info(name, dtype, list(shape))


def _model(nodes, *, inputs=None, outputs=None, initializers=(), opset=18, **graph_kwargs):
    graph = h.make_graph(
        nodes,
        "synthetic_precision_contract",
        [_value("x")] if inputs is None else inputs,
        [_value("y")] if outputs is None else outputs,
        initializer=list(initializers),
        **graph_kwargs,
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=10)


def _identity():
    return _model([h.make_node("Identity", ["x"], ["y"])])


def _bytes(model, *, check=True):
    # A refusal should generally concern the precision policy, not an invalid
    # test graph. Malformed/external-data tests explicitly opt out of validation.
    if check:
        onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def _audit(model, *, check=True):
    data = _bytes(model, check=check)
    return audit_onnx_fp32(data, expected_sha256=hashlib.sha256(data).hexdigest())


def _reject(model, *, check=True):
    with pytest.raises(PrecisionAuditRejected):
        _audit(model, check=check)


def test_fp32_evidence_binds_exact_bytes_without_claiming_runtime_or_quality():
    data = _bytes(_identity())
    before = bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    evidence = audit_onnx_fp32(data, expected_sha256=digest)
    assert evidence["policy"] == "onnx-graph-fp32-v1"
    assert evidence["graph_fp32_verified"] is True
    assert evidence["weight_sha256"] == digest
    assert evidence["weight_bytes"] == len(data)
    assert evidence["onnx_version"] == onnx.__version__
    assert evidence["ir_version"] == 10
    assert evidence["node_count"] == 1
    assert evidence["opsets"]
    assert evidence["tensor_types"]
    assert evidence["input_types"] == ["FLOAT"]
    assert evidence["output_types"] == ["FLOAT"]
    assert evidence["runtime_precision_verified"] is False
    assert evidence["quality_approved"] is False
    assert json.loads(json.dumps(evidence, allow_nan=False)) == evidence
    assert data == before


def test_dynamic_fp32_shapes_allow_int64_shape_math_and_bool_control():
    model = _model(
        [
            h.make_node("Shape", ["x"], ["shape"]),
            h.make_node("Gather", ["shape", "index"], ["batch"]),
            h.make_node("Greater", ["batch", "zero"], ["positive"]),
            h.make_node("Where", ["positive", "x", "x"], ["y"]),
        ],
        inputs=[_value("x", shape=("batch", 3, "height", "width"))],
        outputs=[_value("y", shape=("batch", 3, "height", "width"))],
        initializers=[h.make_tensor("index", T.INT64, [], [0]),
                      h.make_tensor("zero", T.INT64, [], [0])],
    )
    evidence = _audit(model)
    assert evidence["graph_fp32_verified"] is True
    assert evidence["node_count"] == 4


def test_fp32_layer_norm_default_stash_is_allowed():
    model = _model(
        [h.make_node("LayerNormalization", ["x", "scale"], ["y"])],
        initializers=[h.make_tensor("scale", T.FLOAT, [1], [1.0])],
    )
    assert _audit(model)["graph_fp32_verified"] is True


@pytest.mark.parametrize("dtype", [T.FLOAT16, T.BFLOAT16, T.DOUBLE])
def test_internal_cast_cannot_hide_non_fp32_behind_float_io(dtype):
    model = _model([
        h.make_node("Cast", ["x"], ["reduced"], to=dtype),
        h.make_node("Cast", ["reduced"], ["y"], to=T.FLOAT),
    ])
    assert model.graph.input[0].type.tensor_type.elem_type == T.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == T.FLOAT
    _reject(model)


@pytest.mark.parametrize("dtype", [T.FLOAT16, T.BFLOAT16, T.DOUBLE])
def test_internal_constant_tensor_cannot_hide_non_fp32(dtype):
    tensor = h.make_tensor("constant_data", dtype, [1], [1.0])
    model = _model([
        h.make_node("Constant", [], ["c"], value=tensor),
        h.make_node("Cast", ["c"], ["y"], to=T.FLOAT),
    ], inputs=[])
    _reject(model)


@pytest.mark.parametrize("dtype", [T.FLOAT16, T.BFLOAT16, T.DOUBLE])
def test_non_fp32_initializer_is_rejected_even_when_unused(dtype):
    model = _identity()
    model.graph.initializer.append(h.make_tensor("unused_weight", dtype, [1], [0.5]))
    _reject(model)


@pytest.mark.parametrize("dtype", [T.FLOAT16, T.BFLOAT16, T.DOUBLE])
def test_layer_norm_hidden_stash_precision_is_rejected_with_only_y_output(dtype):
    # No Mean / InvStdDev outputs exist, so inspecting tensor edges alone misses
    # stash_type: it specifies LayerNormalization's internal computation type.
    model = _model(
        [h.make_node("LayerNormalization", ["x", "scale"], ["y"], stash_type=dtype)],
        initializers=[h.make_tensor("scale", T.FLOAT, [1], [1.0])],
    )
    _reject(model)


def test_nonexecuted_if_branch_is_not_exempt_from_precision_audit():
    then = h.make_graph([h.make_node("Identity", ["x"], ["then_y"])],
                        "selected", [], [_value("then_y")])
    otherwise = h.make_graph([
        h.make_node("Cast", ["x"], ["hidden_half"], to=T.FLOAT16),
        h.make_node("Cast", ["hidden_half"], ["else_y"], to=T.FLOAT),
    ], "unselected", [], [_value("else_y")])
    model = _model(
        [h.make_node("If", ["always_true"], ["y"], then_branch=then, else_branch=otherwise)],
        initializers=[h.make_tensor("always_true", T.BOOL, [], [True])],
    )
    _reject(model)


@pytest.mark.parametrize("location", ["../outside-weights.bin", "/private/weights.bin"])
@pytest.mark.parametrize("data_location", [T.DEFAULT, T.EXTERNAL])
def test_external_data_is_rejected_without_reading_any_external_asset(
        monkeypatch, location, data_location):
    tensor = h.make_tensor("weight", T.FLOAT, [1], [1.0])
    tensor.ClearField("float_data")
    tensor.data_location = data_location
    tensor.external_data.add(key="location", value=location)
    tensor.external_data.add(key="offset", value="0")
    model = _model([h.make_node("Add", ["x", "weight"], ["y"])], initializers=[tensor])
    attempted = []

    def unexpected_read(*args, **kwargs):
        attempted.append(True)
        raise AssertionError("graph auditing must not read external weights")

    monkeypatch.setattr(onnx.external_data_helper, "load_external_data_for_model", unexpected_read)
    monkeypatch.setattr(onnx.external_data_helper, "load_external_data_for_tensor", unexpected_read)
    _reject(model, check=False)
    assert attempted == []


def test_external_data_in_tensor_attribute_is_also_rejected(monkeypatch):
    tensor = h.make_tensor("external_constant", T.FLOAT, [1], [1.0])
    tensor.external_data.add(key="location", value="../attribute.bin")
    model = _model([h.make_node("Constant", [], ["y"], value=tensor)], inputs=[])

    def unexpected_read(*args, **kwargs):
        raise AssertionError("tensor attributes may not fetch external data")

    monkeypatch.setattr(onnx.external_data_helper, "load_external_data_for_tensor", unexpected_read)
    _reject(model, check=False)


def _sparse(dtype):
    return h.make_sparse_tensor(
        h.make_tensor("sparse_weight", dtype, [1], [1.0]),
        h.make_tensor("indices", T.INT64, [1], [0]),
        [1],
    )


@pytest.mark.parametrize("kind", ["initializer", "constant_attribute"])
def test_sparse_tensor_non_fp32_values_are_audited(kind):
    sparse = _sparse(T.FLOAT16)
    if kind == "initializer":
        model = _model([h.make_node("Identity", ["x"], ["y"])],
                       sparse_initializer=[sparse])
    else:
        model = _model([
            h.make_node("Constant", [], ["c"], sparse_value=sparse),
            h.make_node("Cast", ["c"], ["y"], to=T.FLOAT),
        ], inputs=[])
    _reject(model)


def test_external_data_in_sparse_values_is_rejected():
    sparse = _sparse(T.FLOAT)
    sparse.values.external_data.add(key="location", value="../sparse.bin")
    model = _model([h.make_node("Identity", ["sparse_weight"], ["y"])],
                   inputs=[], sparse_initializer=[sparse])
    _reject(model, check=False)


def test_quantize_dequantize_round_trip_with_float_io_is_rejected():
    model = _model([
        h.make_node("QuantizeLinear", ["x", "scale", "zero"], ["quantized"]),
        h.make_node("DequantizeLinear", ["quantized", "scale", "zero"], ["y"]),
    ], initializers=[h.make_tensor("scale", T.FLOAT, [], [0.25]),
                     h.make_tensor("zero", T.UINT8, [], [0])])
    _reject(model)


def test_dynamic_quantization_with_float_io_is_rejected():
    model = _model([
        h.make_node("DynamicQuantizeLinear", ["x"], ["quantized", "scale", "zero"]),
        h.make_node("DequantizeLinear", ["quantized", "scale", "zero"], ["y"]),
    ])
    _reject(model)


def test_custom_domain_cannot_claim_float32_from_declared_io_only():
    model = _model([h.make_node("UnspecifiedKernel", ["x"], ["y"], domain="custom")])
    model.opset_import.append(h.make_opsetid("custom", 1))
    _reject(model)


@pytest.mark.parametrize("used", [True, False])
def test_local_function_definitions_are_not_silently_trusted(used):
    function = h.make_function("local", "IdentityFunction", ["a"], ["b"],
                               [h.make_node("Identity", ["a"], ["b"])],
                               [h.make_opsetid("", 18)])
    node = (h.make_node("IdentityFunction", ["x"], ["y"], domain="local")
            if used else h.make_node("Identity", ["x"], ["y"]))
    model = _model([node])
    model.functions.append(function)
    model.opset_import.append(h.make_opsetid("local", 1))
    _reject(model)


def test_future_opset_is_not_verified_using_older_schema_semantics():
    model = _identity()
    model.opset_import[0].version = onnx.defs.onnx_opset_version() + 1
    _reject(model, check=False)


def test_unknown_standard_operator_fails_closed():
    model = _model([h.make_node("UnknownTensorKernel", ["x"], ["y"])])
    _reject(model, check=False)


def test_unresolved_internal_tensor_type_after_inference_fails_closed(monkeypatch):
    model = _model([
        h.make_node("Identity", ["x"], ["internal"]),
        h.make_node("Identity", ["internal"], ["y"]),
    ], value_info=[_value("internal", dtype=T.UNDEFINED)])
    # Missing original type metadata can legitimately be inferred. This forces
    # the inference boundary to leave a type unresolved, which must not pass.
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", lambda model, **kwargs: model)
    _reject(model, check=False)


def test_missing_original_internal_type_can_be_resolved_by_strict_inference():
    model = _model([
        h.make_node("Identity", ["x"], ["internal"]),
        h.make_node("Identity", ["internal"], ["y"]),
    ])
    assert _audit(model)["graph_fp32_verified"] is True


def test_standard_schema_function_with_hidden_double_cast_is_rejected():
    # The opset-18 ReduceLogSumExp standard function casts to DOUBLE internally,
    # even when every tensor declared in the model itself is FLOAT.
    model = _model([h.make_node("ReduceLogSumExp", ["x"], ["y"])])
    _reject(model)


def test_quantization_annotations_are_not_accepted_as_fp32_metadata():
    model = _identity()
    annotation = model.graph.quantization_annotation.add(tensor_name="x")
    annotation.quant_parameter_tensor_names.add(key="SCALE_TENSOR", value="scale")
    model.graph.initializer.append(h.make_tensor("scale", T.FLOAT, [], [0.5]))
    _reject(model)


def test_training_graph_is_not_silently_ignored():
    model = _identity()
    training = model.training_info.add()
    training.initialization.CopyFrom(h.make_graph([], "initialization", [], []))
    training.algorithm.CopyFrom(h.make_graph([], "training", [], []))
    _reject(model)


def test_integer_only_graph_is_not_an_fp32_image_candidate():
    model = _model([h.make_node("Identity", ["x"], ["y"])],
                   inputs=[_value("x", dtype=T.INT64)], outputs=[_value("y", dtype=T.INT64)])
    _reject(model)


def test_unused_float_weight_cannot_disguise_integer_image_io():
    model = _model([h.make_node("Identity", ["x"], ["y"])],
                   inputs=[_value("x", dtype=T.INT64)], outputs=[_value("y", dtype=T.INT64)],
                   initializers=[h.make_tensor("unused", T.FLOAT, [1], [0.5])])
    _reject(model)


def test_initializer_as_input_is_not_a_runtime_float_image_input():
    model = _model([h.make_node("Identity", ["x"], ["y"])],
                   initializers=[h.make_tensor("x", T.FLOAT, [1], [0.5])])
    _reject(model)


def test_float_constant_only_graph_has_no_runtime_image_input():
    model = _model([h.make_node("Constant", [], ["y"],
                              value=h.make_tensor("constant", T.FLOAT, [1], [0.5]))], inputs=[])
    _reject(model)


@pytest.mark.parametrize("operator", ["ConstantOfShape", "RandomUniform", "EyeLike"])
def test_operator_dtype_or_tensor_attribute_cannot_hide_non_fp32(operator):
    if operator == "ConstantOfShape":
        nodes = [h.make_node("Shape", ["x"], ["shape"]),
                 h.make_node("ConstantOfShape", ["shape"], ["hidden"],
                             value=h.make_tensor("fill", T.FLOAT16, [1], [1.0]))]
        inputs, outputs = [_value("x")], [_value("y")]
    elif operator == "RandomUniform":
        nodes = [h.make_node("RandomUniform", [], ["hidden"], shape=[1], dtype=T.DOUBLE)]
        inputs, outputs = [_value("x")], [_value("y")]
    else:
        nodes = [h.make_node("EyeLike", ["x"], ["hidden"], dtype=T.FLOAT16)]
        inputs, outputs = [_value("x", shape=(2, 2))], [_value("y", shape=(2, 2))]
    nodes.append(h.make_node("Cast", ["hidden"], ["y"], to=T.FLOAT))
    _reject(_model(nodes, inputs=inputs, outputs=outputs))


def test_float_to_integer_round_trip_is_not_fp32_arithmetic():
    model = _model([
        h.make_node("Cast", ["x"], ["truncated"], to=T.INT64),
        h.make_node("Cast", ["truncated"], ["y"], to=T.FLOAT),
    ])
    _reject(model)


def test_two_fp32_if_branches_are_audited_and_counted():
    then = h.make_graph([h.make_node("Identity", ["x"], ["then_y"])],
                        "then", [], [_value("then_y")])
    otherwise = h.make_graph([h.make_node("Identity", ["x"], ["else_y"])],
                             "else", [], [_value("else_y")])
    model = _model(
        [h.make_node("If", ["condition"], ["y"], then_branch=then, else_branch=otherwise)],
        initializers=[h.make_tensor("condition", T.BOOL, [], [True])],
    )
    evidence = _audit(model)
    assert evidence["graph_fp32_verified"] is True
    assert evidence["node_count"] == 3


def test_sequence_input_does_not_count_as_verified_tensor_precision():
    model = _model([h.make_node("SequenceAt", ["sequence", "index"], ["y"])],
                   inputs=[h.make_tensor_sequence_value_info("sequence", T.FLOAT, [1])],
                   initializers=[h.make_tensor("index", T.INT64, [], [0])])
    _reject(model)


def test_internal_sequence_cannot_hide_behind_float_tensor_io():
    model = _model([
        h.make_node("SequenceConstruct", ["x"], ["sequence"]),
        h.make_node("SequenceAt", ["sequence", "index"], ["y"]),
    ], initializers=[h.make_tensor("index", T.INT64, [], [0])])
    _reject(model)


@pytest.mark.parametrize("data", [b"", b"not an ONNX model", b"\xff\x80\xff"])
def test_malformed_model_bytes_are_rejected(data):
    with pytest.raises(PrecisionAuditRejected):
        audit_onnx_fp32(data, expected_sha256=hashlib.sha256(data).hexdigest())


def test_expected_hash_must_match_exact_model_bytes():
    data = _bytes(_identity())
    with pytest.raises(PrecisionAuditRejected):
        audit_onnx_fp32(data, expected_sha256="0" * 64)


@pytest.mark.parametrize("data", [None, "model.onnx", bytearray(b"model"), memoryview(b"model"), 7])
def test_nonbytes_api_input_is_rejected(data):
    with pytest.raises(PrecisionAuditRejected):
        audit_onnx_fp32(data, expected_sha256="0" * 64)


@pytest.mark.parametrize("digest", [None, 7, True, "", "a" * 63, "z" * 64])
def test_invalid_expected_digest_is_rejected(digest):
    data = _bytes(_identity())
    with pytest.raises(PrecisionAuditRejected):
        audit_onnx_fp32(data, expected_sha256=digest)


def test_missing_onnx_dependency_fails_closed_without_inference(monkeypatch):
    data = _bytes(_identity())
    original_import = builtins.__import__

    def deny_onnx(name, *args, **kwargs):
        if name == "onnx":
            raise ImportError("synthetic missing ONNX dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", deny_onnx)
    with pytest.raises(PrecisionAuditRejected, match="ONNX.*required"):
        audit_onnx_fp32(data, expected_sha256=hashlib.sha256(data).hexdigest())


def test_tiny_audited_fp32_convolution_really_executes_on_ort_cpu(tmp_path):
    model = _model(
        [h.make_node("Conv", ["x", "weight"], ["y"], name="tiny_fp32_conv")],
        inputs=[_value("x", shape=(1, 1, 3, 3))],
        outputs=[_value("y", shape=(1, 1, 3, 3))],
        initializers=[h.make_tensor("weight", T.FLOAT, [1, 1, 1, 1], [2.0])],
    )
    data = _bytes(model)
    evidence = audit_onnx_fp32(data, expected_sha256=hashlib.sha256(data).hexdigest())
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(tmp_path / "tiny_cpu_graph")
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
    source = np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)
    result = session.run(["y"], {"x": source})[0]
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, source * np.float32(2.0))
    profile_path = session.end_profiling()
    with open(profile_path, encoding="utf-8") as handle:
        events = json.load(handle)
    convolutions = [event["args"] for event in events
                    if event.get("cat") == "Node" and event.get("args", {}).get("op_name") == "Conv"
                    and "provider" in event.get("args", {})]
    assert convolutions and all(event["provider"] == "CPUExecutionProvider"
                                for event in convolutions)
    assert evidence["graph_fp32_verified"] is True
    assert evidence["runtime_precision_verified"] is False
    assert evidence["quality_approved"] is False
