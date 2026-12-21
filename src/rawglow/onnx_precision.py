"""Conservative, read-only evidence of an ONNX graph's floating-point types.

The v1 policy covers standard-domain ONNX opsets 1--23, dense or sparse tensors
with FLOAT/INT32/INT64/BOOL elements, and recursively inspected control-flow
subgraphs. It rejects external tensors, model-local functions, custom operators,
training/device configurations, containers, quantization and mixed float/integer
casts. Standard operators implemented as functions are rejected except CastLike
and LayerNormalization, whose concrete bodies must also pass a restricted
primitive-operation audit. Dynamic dimensions are allowed; unknown element types
are not.

This is a graph-type audit, not proof of a runtime kernel's arithmetic, numerical
accuracy, absence of rounding operations, or photographic quality. It neither
loads external data nor executes the model.
"""

from __future__ import annotations

import hashlib
import re

_POLICY = "onnx-graph-fp32-v1"
_MAX_OPSET = 23
_ALLOWED_TYPES = {1: "FLOAT", 6: "INT32", 7: "INT64", 9: "BOOL"}
_QUANTIZED_OPS = frozenset({
    "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear",
    "ConvInteger", "MatMulInteger",
})
_DTYPE_ATTRIBUTES = frozenset({"dtype", "to", "output_dtype"})
_COMPUTE_ATTRIBUTES = frozenset({"stash_type", "softmax_precision", "precision"})
_FUNCTIONS = frozenset({"CastLike", "LayerNormalization"})
_LAYER_NORM_PRIMITIVES = frozenset({
    "Constant", "Cast", "Shape", "Size", "Slice", "Neg", "ConstantOfShape",
    "Concat", "Flatten", "ReduceMean", "Mul", "Sub", "Add", "Sqrt", "Div",
    "Identity", "Reshape", "Reciprocal",
})


class PrecisionAuditRejected(ValueError):
    """The supplied bytes do not satisfy the conservative FP32 graph policy."""


class _Audit:
    def __init__(self, onnx, model):
        self.onnx = onnx
        self.model = model
        self.types = set()
        self.node_count = 0
        self.function_bodies = set()
        self.version = self._opset()

    def _opset(self) -> int:
        imports = list(self.model.opset_import)
        if len(imports) != 1 or imports[0].domain != "":
            raise PrecisionAuditRejected("exactly one standard-domain opset is required")
        version = int(imports[0].version)
        if not 1 <= version <= min(_MAX_OPSET, self.onnx.defs.onnx_opset_version()):
            raise PrecisionAuditRejected("opset is outside the reviewed FP32 policy")
        return version

    def _element_type(self, value: int) -> int:
        value = int(value)
        if value not in _ALLOWED_TYPES:
            raise PrecisionAuditRejected("unsupported or non-FP32 tensor element type")
        self.types.add(value)
        return value

    def _value_type(self, value_type, *, required: bool) -> int | None:
        kind = value_type.WhichOneof("value")
        if kind is None and not required:
            return None
        if kind not in ("tensor_type", "sparse_tensor_type"):
            raise PrecisionAuditRejected("unknown or container value type is not audited")
        element = getattr(value_type, kind).elem_type
        if not element and not required:
            return None
        return self._element_type(element)

    def scan_messages(self, message, *, required: bool) -> None:
        """Inspect every tensor/type, including list attributes and sparse values."""
        name = message.DESCRIPTOR.full_name
        if name == "onnx.TensorProto":
            if message.data_location != self.onnx.TensorProto.DEFAULT or message.external_data:
                raise PrecisionAuditRejected("external tensor data is not allowed")
            self._element_type(message.data_type)
        elif name == "onnx.TypeProto":
            self._value_type(message, required=required)
        for field, value in message.ListFields():
            if field.message_type is None:
                continue
            repeated = getattr(field, "is_repeated", None)
            if repeated is None:
                repeated = field.label == field.LABEL_REPEATED
            if repeated:
                for child in value:
                    self.scan_messages(child, required=required)
            else:
                self.scan_messages(value, required=required)

    def _schema(self, node, *, version=None):
        if (node.domain != "" or getattr(node, "overload", "")
                or getattr(node, "device_configurations", ())):
            raise PrecisionAuditRejected("custom or device-configured operators are not audited")
        if node.op_type in _QUANTIZED_OPS or node.op_type.startswith("QLinear"):
            raise PrecisionAuditRejected("quantization operators are not FP32 candidates")
        try:
            schema = self.onnx.defs.get_schema(node.op_type, version or self.version, "")
        except self.onnx.defs.SchemaError:
            raise PrecisionAuditRejected("operator has no supported standard schema") from None
        if ((schema.has_function or schema.has_context_dependent_function)
                and node.op_type not in _FUNCTIONS):
            raise PrecisionAuditRejected("standard function operator is outside the reviewed policy")
        return schema

    def _standard_function(self, node, schema, types: dict[str, int]) -> None:
        """Audit the concrete body of the two narrowly supported schema functions.

        This deliberately is not a general ONNX function expander. The reviewed
        LayerNormalization primitives preserve their input element types except
        explicit Cast/Constant/shape operations, inspected here. No nested
        function or subgraph is admitted into one of these bodies.
        """
        if not (schema.has_function or schema.has_context_dependent_function):
            return
        if schema.has_context_dependent_function:
            inputs = [self.onnx.helper.make_tensor_type_proto(types[name], None)
                      if name else self.onnx.TypeProto() for name in node.input]
            versions = [value for value in schema.context_dependent_function_opset_versions
                        if value <= self.version]
            if not versions:
                raise PrecisionAuditRejected("no reviewed standard function body is available")
            payload = schema.get_context_dependent_function_with_opset_version(
                max(versions), node.SerializeToString(),
                [value.SerializeToString() for value in inputs])
            if not payload:
                raise PrecisionAuditRejected("standard function body cannot be inspected")
            function = self.onnx.FunctionProto.FromString(payload)
        else:
            function = schema.function_body
        imports = list(function.opset_import)
        if (len(imports) != 1 or imports[0].domain != ""
                or not 1 <= imports[0].version <= self.version):
            raise PrecisionAuditRejected("standard function has an unreviewed opset")
        attributes = {name: definition.default_value
                      for name, definition in schema.attributes.items()}
        attributes.update({value.name: value for value in node.attribute})
        permitted = {"Cast"} if node.op_type == "CastLike" else _LAYER_NORM_PRIMITIVES
        if not function.node or (node.op_type == "CastLike" and len(function.node) != 1):
            raise PrecisionAuditRejected("standard function body differs from reviewed structure")
        for child in function.node:
            if child.op_type not in permitted:
                raise PrecisionAuditRejected("standard function contains an unreviewed primitive")
            for attribute in child.attribute:
                if attribute.ref_attr_name:
                    source = attributes.get(attribute.ref_attr_name)
                    if source is None or source.type != attribute.type:
                        raise PrecisionAuditRejected("standard function attribute cannot be resolved")
                    name = attribute.name
                    attribute.CopyFrom(source)
                    attribute.name = name
                    attribute.ClearField("ref_attr_name")
                if attribute.type in (self.onnx.AttributeProto.GRAPH,
                                      self.onnx.AttributeProto.GRAPHS):
                    raise PrecisionAuditRejected("nested standard function graphs are not audited")
            child_schema = self._schema(child, version=imports[0].version)
            if child_schema.has_function or child_schema.has_context_dependent_function:
                raise PrecisionAuditRejected("nested standard functions are not audited")
            self._attributes(child, child_schema)
            if node.op_type == "LayerNormalization" and child.op_type == "Cast":
                cast = next((value for value in child.attribute if value.name == "to"), None)
                if cast is None or cast.i != 1:
                    raise PrecisionAuditRejected("normalization function contains a non-FP32 cast")
        self.scan_messages(function, required=True)
        self.function_bodies.add((node.op_type, int(imports[0].version),
                                  hashlib.sha256(function.SerializeToString()).hexdigest()))

    def _attributes(self, node, schema) -> None:
        explicit = {}
        for attribute in node.attribute:
            if attribute.name in explicit or attribute.ref_attr_name:
                raise PrecisionAuditRejected("duplicate or referenced attributes are not audited")
            explicit[attribute.name] = attribute
        for name, definition in schema.attributes.items():
            attribute = explicit.get(name, definition.default_value)
            if not attribute.type:
                continue
            if name in _COMPUTE_ATTRIBUTES:
                if attribute.type != self.onnx.AttributeProto.INT or attribute.i != 1:
                    raise PrecisionAuditRejected("operator computation precision is not FP32")
            elif name in _DTYPE_ATTRIBUTES:
                if attribute.type != self.onnx.AttributeProto.INT:
                    raise PrecisionAuditRejected("operator dtype attribute cannot be audited")
                self._element_type(attribute.i)
            elif "precision" in name or "dtype" in name:
                raise PrecisionAuditRejected("operator has an unreviewed precision attribute")

    def graphs(self, graph, inherited: dict[str, int] | None = None,
               *, required: bool) -> None:
        if graph.quantization_annotation:
            raise PrecisionAuditRejected("quantization annotations are not FP32 evidence")
        types = dict(inherited or {})
        local_types = {}
        for value in (*graph.input, *graph.output, *graph.value_info):
            dtype = self._value_type(value.type, required=required)
            if dtype is not None:
                if value.name in local_types and local_types[value.name] != dtype:
                    raise PrecisionAuditRejected("conflicting graph element types")
                local_types[value.name] = dtype
        for value in graph.initializer:
            dtype = self._element_type(value.data_type)
            if value.name in local_types and local_types[value.name] != dtype:
                raise PrecisionAuditRejected("initializer and graph element types disagree")
            local_types[value.name] = dtype
        for value in graph.sparse_initializer:
            dtype = self._element_type(value.values.data_type)
            if value.values.name in local_types and local_types[value.values.name] != dtype:
                raise PrecisionAuditRejected("sparse initializer and graph element types disagree")
            local_types[value.values.name] = dtype
        # A local output must never borrow a same-named value's type from an
        # enclosing graph when its own inference failed.
        for node in graph.node:
            for name in node.output:
                types.pop(name, None)
        types.update(local_types)
        for node in graph.node:
            schema = self._schema(node)
            self._attributes(node, schema)
            if required:
                self.node_count += 1
                for name in (*node.input, *node.output):
                    if name and name not in types:
                        raise PrecisionAuditRejected("node input or output element type is unknown")
                self._standard_function(node, schema, types)
                if node.op_type in ("Cast", "CastLike"):
                    source, target = types[node.input[0]], types[node.output[0]]
                    if (source == 1) != (target == 1):
                        raise PrecisionAuditRejected("mixed floating-point and integer/bool cast")
            for attribute in node.attribute:
                if attribute.type == self.onnx.AttributeProto.GRAPH:
                    self.graphs(attribute.g, types, required=required)
                elif attribute.type == self.onnx.AttributeProto.GRAPHS:
                    for child in attribute.graphs:
                        self.graphs(child, types, required=required)

    def run(self) -> dict:
        model = self.model
        if not model.HasField("graph") or model.ir_version <= 0:
            raise PrecisionAuditRejected("a versioned inference graph is required")
        if model.functions or model.training_info or getattr(model, "configuration", ()):
            raise PrecisionAuditRejected("functions, training or device configurations are not audited")
        self.scan_messages(model, required=False)
        self.graphs(model.graph, required=False)
        self.onnx.checker.check_model(model, full_check=True, check_custom_domain=True)
        inferred = self.onnx.shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True, data_prop=False)
        self.scan_messages(inferred, required=True)
        self.graphs(inferred.graph, required=True)
        initializers = {value.name for value in inferred.graph.initializer}
        initializers.update(value.values.name for value in inferred.graph.sparse_initializer)
        input_types = [self._value_type(value.type, required=True)
                       for value in inferred.graph.input if value.name not in initializers]
        output_types = [self._value_type(value.type, required=True)
                        for value in inferred.graph.output]
        if 1 not in input_types or not output_types or any(value != 1 for value in output_types):
            raise PrecisionAuditRejected("runtime FP32 input and exclusively FP32 outputs are required")
        return {
            "schema_version": 1,
            "policy": _POLICY,
            "graph_fp32_verified": True,
            "onnx_version": self.onnx.__version__,
            "ir_version": int(model.ir_version),
            "opsets": [{"domain": "", "version": self.version}],
            "node_count": self.node_count,
            "tensor_types": [_ALLOWED_TYPES[value] for value in sorted(self.types)],
            "input_types": [_ALLOWED_TYPES[value] for value in input_types],
            "output_types": [_ALLOWED_TYPES[value] for value in output_types],
            "standard_function_bodies": [
                {"operator": name, "opset": version, "sha256": digest}
                for name, version, digest in sorted(self.function_bodies)],
            "runtime_precision_verified": False,
            "quality_approved": False,
        }


def audit_onnx_fp32(model_bytes: bytes, *, expected_sha256: str) -> dict:
    """Audit exactly the hashed bytes; never read external paths or run inference.

    Errors deliberately omit parser details, tensor names, attributes and paths.
    A passing result certifies the v1 graph policy only. It cannot be used as a
    certificate that an execution provider used FP32 internally.
    """
    if type(model_bytes) is not bytes or not model_bytes:
        raise PrecisionAuditRejected("nonempty model bytes are required")
    if type(expected_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", expected_sha256):
        raise PrecisionAuditRejected("a canonical SHA256 is required")
    actual = hashlib.sha256(model_bytes).hexdigest()
    if actual != expected_sha256:
        raise PrecisionAuditRejected("model bytes differ from the expected SHA256")
    try:
        import onnx
    except ImportError:
        raise PrecisionAuditRejected("ONNX is required for graph precision auditing") from None
    try:
        model = onnx.load_model_from_string(model_bytes)
        result = _Audit(onnx, model).run()
    except PrecisionAuditRejected:
        raise
    except Exception:  # noqa: BLE001 - sanitize untrusted parser diagnostics; fail closed.
        raise PrecisionAuditRejected("ONNX graph validation or type inference failed") from None
    result.update(weight_sha256=actual, weight_bytes=len(model_bytes))
    return result
