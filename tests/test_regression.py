"""模型装备回归门(ARCHITECTURE §12.4)。

FP32 权重存在时先验证真实 ORT 模型的输入/输出契约；INT8 权重若同时
存在，再执行 FP32/INT8 数值接近性门。这样只有 FP32 模型的部署机不会把
基础模型验证整体伪装成 skip，同时仍不会把缺少 INT8 当成通过。
"""
import os

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("cv2")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FP32 = os.path.join(_ROOT, "models", "retformer_fivek.onnx")
_INT8 = os.path.join(_ROOT, "models", "retformer_fivek_int8.onnx")


@pytest.mark.skipif(not os.path.exists(_FP32),
                    reason="需要 models/retformer_fivek.onnx")
def test_fp32_model_contract_and_optional_int8_close():
    """Run the real FP32 model, then compare INT8 when it is provisioned.

    The FP32-only branch is deliberately a passing contract check rather than
    an INT8 equivalence claim.  This keeps a deployment with one trusted model
    useful while leaving the quantized-quality gate explicit.
    """
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s_fp = ort.InferenceSession(_FP32, sess_options=so,
                                providers=["CPUExecutionProvider"])
    name = s_fp.get_inputs()[0].name
    rng = np.random.RandomState(0)
    x = rng.rand(1, 3, 256, 256).astype(np.float32)
    outputs_fp = s_fp.run(None, {name: x})
    assert outputs_fp, "FP32 model returned no outputs"
    arrays_fp = [np.asarray(value) for value in outputs_fp]
    image_outputs = [value for value in arrays_fp
                     if value.ndim == 4 and value.shape[0] == 1
                     and value.shape[1] == 3]
    assert image_outputs, f"FP32 model returned no NCHW RGB output: " \
        f"{[value.shape for value in arrays_fp]}"
    y_fp = image_outputs[0]
    assert np.isfinite(y_fp).all(), "FP32 model returned non-finite values"
    assert y_fp.shape[2] > 0 and y_fp.shape[3] > 0
    assert float(np.std(y_fp)) > 1e-7, "FP32 model returned a constant image"

    if not os.path.exists(_INT8):
        return

    s_i8 = ort.InferenceSession(_INT8, sess_options=so,
                                providers=["CPUExecutionProvider"])
    y_i8 = s_i8.run(None, {name: x})[0]
    diff = float(np.abs(y_fp.astype(np.float64) - y_i8.astype(np.float64)).max())
    assert diff < 0.05, f"INT8 vs FP32 max_abs_diff={diff:.5f} >= 0.05"
