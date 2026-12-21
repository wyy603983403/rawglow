"""Model-free contracts for the opt-in CPU exposure experiment."""
import numpy as np
import pytest
from rawglow.studio_color import lift_face_shadows


def test_lift_preserves_ratios_source_and_outside_region():
    rgb = np.full((100, 100, 3), [.08, .04, .02], dtype=np.float32)
    source = rgb.copy()
    out = lift_face_shadows(rgb, [(30, 30, 40, 40)])
    np.testing.assert_array_equal(rgb, source)
    np.testing.assert_array_equal(out[:10], rgb[:10])
    assert out[50, 50, 0] > rgb[50, 50, 0]
    np.testing.assert_allclose(out[..., 0], out[..., 1] * 2)
    np.testing.assert_allclose(out[..., 1], out[..., 2] * 2)
    assert out.dtype == np.float32 and out.max() <= 1


def test_overlap_is_order_independent_and_duplicate_safe():
    rgb = np.full((100, 100, 3), .08, dtype=np.float32)
    boxes = [(20, 20, 40, 40), (35, 30, 40, 40)]
    a = lift_face_shadows(rgb, boxes)
    np.testing.assert_array_equal(a, lift_face_shadows(rgb, boxes[::-1]))
    np.testing.assert_array_equal(a, lift_face_shadows(rgb, boxes + boxes))


def test_highlights_and_black_are_unchanged():
    rgb = np.full((100, 100, 3), .08, dtype=np.float32)
    rgb[45:50, 45:50] = .95
    rgb[50:55, 50:55] = 0
    out = lift_face_shadows(rgb, [(20, 20, 60, 60)])
    np.testing.assert_array_equal(out[45:50, 45:50], rgb[45:50, 45:50])
    np.testing.assert_array_equal(out[50:55, 50:55], rgb[50:55, 50:55])


def test_bright_faces_and_invalid_geometry_are_noops():
    rgb = np.full((60, 60, 3), .5, dtype=np.float32)
    np.testing.assert_array_equal(rgb, lift_face_shadows(rgb, [(0, 0, 60, 60)]))
    np.testing.assert_array_equal(rgb, lift_face_shadows(rgb, [(90, 90, 5, 5), (0, 0, -5, 5)]))


def test_precision_and_gain_validation():
    with pytest.raises(ValueError):
        lift_face_shadows(np.zeros((10, 10, 3), dtype=np.uint8), [])
    with pytest.raises(ValueError):
        lift_face_shadows(np.zeros((10, 10, 3), dtype=np.float32), [], max_gain=10)
