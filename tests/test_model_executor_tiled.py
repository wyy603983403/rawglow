"""Tiled execution on tiny real ONNX convolutions, never photographs.

A two-layer 3x3 box filter has receptive radius 2: with context >= 2 the tiled
result must equal the whole-frame result; with context 1 it must not, which is
why a real candidate needs an explicit whole-frame comparison.
"""

import hashlib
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

PATH = "models/nafnet_denoise_sidd_w32.onnx"


def _box_graph(spatial=("height", "width")):
    kernel = np.full((3, 1, 3, 3), 1 / 9, dtype=np.float32)
    nodes = [h.make_node("Conv", ["rgb", "k"], ["mid"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=3),
             h.make_node("Conv", ["mid", "k"], ["result"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=3)]
    graph = h.make_graph(nodes, "synthetic_box_radius_two",
                         [h.make_tensor_value_info("rgb", T.FLOAT, [1, 3, *spatial])],
                         [h.make_tensor_value_info("result", T.FLOAT, [1, 3, *spatial])],
                         [onnx.numpy_helper.from_array(kernel, "k")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def _admit(tmp_path, payload):
    weight = tmp_path / "nafnet_denoise_sidd_w32.onnx"
    weight.write_bytes(payload)
    candidate = ml.admit_candidate(
        "denoise_nafnet_w32",
        registry_models=[{"name": "denoise_nafnet_w32", "path": PATH, "input_range": [0, 1],
                          "color": "rgb"}],
        sources={"models": [{"path": PATH, "sha256": hashlib.sha256(payload).hexdigest(),
                             "status": "synthetic_test_only", "code_license": {"spdx": "MIT"}}]},
        models_root=tmp_path)
    return weight, candidate


@pytest.fixture
def case(tmp_path):
    weight, candidate = _admit(tmp_path, _box_graph())
    rng = np.random.default_rng(20261003)
    return SimpleNamespace(weight=weight, candidate=candidate, icc=srgb_profile_bytes(),
                           rgb=rng.random((150, 210, 3), dtype=np.float32))


def _run(case, tile, overlap, **kwargs):
    if tile is None:
        bundle = ml.lane_recipe(case.candidate, tile=None, overlap=0, strength=1.0)
        return me.run_candidate_whole_frame(bundle, weight_path=case.weight, rgb=case.rgb,
                                            icc_profile=case.icc, cpu_budget=2, **kwargs)
    bundle = ml.lane_recipe(case.candidate, tile=tile, overlap=overlap, strength=1.0)
    return me.run_candidate_tiled(bundle, weight_path=case.weight, rgb=case.rgb,
                                  icc_profile=case.icc, cpu_budget=2, **kwargs)


@pytest.mark.parametrize("height, width, tile, overlap", [(37, 53, 16, 3), (64, 64, 64, 2),
                                                          (5, 7, 64, 2), (100, 3, 70, 10)])
def test_windows_partition_frame_without_padding(height, width, tile, overlap):
    windows = me._tile_windows(height, width, tile, overlap)
    cover = np.zeros((height, width), dtype=np.int32)
    for (t, l, b, r), (wt, wl, wb, wr) in windows:
        cover[t:b, l:r] += 1
        assert 0 <= wt <= t < b <= wb <= height and 0 <= wl <= l < r <= wr <= width
        assert t - wt <= overlap and wb - b <= overlap and l - wl <= overlap and wr - r <= overlap
        assert wb - wt <= tile and wr - wl <= tile
    assert (cover == 1).all()


def test_tiled_equals_whole_frame_when_context_covers_receptive_field(case):
    whole, whole_evidence = _run(case, None, 0)
    tiled, evidence = _run(case, 64, 3)
    np.testing.assert_allclose(tiled, whole, rtol=0, atol=1e-6)
    assert tiled.shape == case.rgb.shape and tiled.dtype == np.float32
    assert evidence["execution"]["policy"] == "tiled-context-fp32-v1"
    assert evidence["execution"]["tiling"] == {"tile": 64, "overlap": 3, "windows": 12,
                                               "padding": "none_clipped_to_frame",
                                               "stitching": "core_copy"}
    assert evidence["scope"] == "opt_in_tiled_research"
    assert whole_evidence["execution"]["policy"] == "whole-frame-fp32-v1"
    assert whole_evidence["execution"]["tiling"]["windows"] == 1
    assert evidence["run_identity"] != whole_evidence["run_identity"]
    assert evidence["quality_approved"] is False and evidence["runtime_precision_verified"] is False


def test_context_smaller_than_receptive_field_creates_seams(case):
    whole, _ = _run(case, None, 0)
    tiled, _ = _run(case, 64, 1)
    assert float(np.abs(tiled - whole).max()) > 1e-4


def test_one_session_runs_every_window(case, monkeypatch):
    real = ort.InferenceSession
    built, runs = [], []
    def observed(*args, **kwargs):
        session = real(*args, **kwargs)
        actual_run = session.run
        def run(*a, **k):
            runs.append(a[1][next(iter(a[1]))].shape)
            return actual_run(*a, **k)
        session.run = run
        built.append(session)
        return session
    monkeypatch.setattr(ort, "InferenceSession", observed)
    _, evidence = _run(case, 64, 3)
    assert len(built) == 1 and len(runs) == evidence["execution"]["tiling"]["windows"] == 12
    assert all(shape[:2] == (1, 3) and shape[2] <= 64 and shape[3] <= 64 for shape in runs)


def test_recipes_are_not_interchangeable(case):
    whole_bundle = ml.lane_recipe(case.candidate, tile=None, overlap=0, strength=1.0)
    tiled_bundle = ml.lane_recipe(case.candidate, tile=64, overlap=3, strength=1.0)
    args = {"weight_path": case.weight, "rgb": case.rgb, "icc_profile": case.icc, "cpu_budget": 2}
    with pytest.raises(me.CandidateExecutionError, match="int tile"):
        me.run_candidate_tiled(whole_bundle, **args)
    with pytest.raises(me.CandidateExecutionError, match="tile=None"):
        me.run_candidate_whole_frame(tiled_bundle, **args)
    zero_context = ml.lane_recipe(case.candidate, tile=64, overlap=0, strength=1.0)
    with pytest.raises(me.CandidateExecutionError, match="overlap >= 1"):
        me.run_candidate_tiled(zero_context, **args)


def test_static_spatial_dimensions_refuse_tiling(tmp_path):
    weight, candidate = _admit(tmp_path, _box_graph(spatial=(150, 210)))
    rgb = np.random.default_rng(1).random((150, 210, 3), dtype=np.float32)
    bundle = ml.lane_recipe(candidate, tile=64, overlap=3, strength=1.0)
    with pytest.raises(me.CandidateExecutionError):
        me.run_candidate_tiled(bundle, weight_path=weight, rgb=rgb,
                               icc_profile=srgb_profile_bytes(), cpu_budget=2)


def test_tiled_input_is_not_mutated(case):
    before = case.rgb.copy()
    _run(case, 64, 3)
    assert np.array_equal(case.rgb, before)
