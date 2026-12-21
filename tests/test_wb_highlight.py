"""Model-free contracts for the opt-in white-balance highlight fade."""
import cv2
import numpy as np
import pytest
from rawglow import studio_color as color
from rawglow.studio_color import gray_world_wb


@pytest.mark.parametrize("height", [0, 13, 137])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("strength", [0, .18, 1.0])
def test_vibrance_strips_exact_reference(height, dtype, strength):
    rgb = np.random.default_rng(41).random((height, 31, 3), dtype=dtype)
    rgb = (rgb * 1.4 - .2)[:, ::2]
    original = rgb.copy()
    rgb.setflags(write=False)
    expected = np.clip(rgb, 0, 1)
    if strength > 0:
        working = expected.astype(np.float32)
        mx, mn = working.max(axis=-1), working.min(axis=-1)
        sat = np.where(mx > 1e-6, 1 - mn / np.maximum(mx, 1e-6), 0)
        factor = 1 + strength
        per = factor - (factor - 1) * np.clip(sat / .45, 0, 1)
        gray = working.mean(axis=-1, keepdims=True)
        expected = np.clip(gray + (working-gray) * per[..., None], 0, 1)
    result = color.vibrance(rgb, strength)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(rgb, original)
    assert not np.shares_memory(result, rgb)


def test_adaptive_skin_vibrance_guard_leaves_masked_pixels_natural():
    rgb = np.array([[[.72, .38, .30], [.22, .38, .72]]], dtype=np.float32)
    mask = np.array([[1.0, 0.0]], dtype=np.float32)
    before = rgb.copy()
    protected = color.vibrance(rgb, strength=.5, skin_mask=mask)
    ordinary = color.vibrance(rgb, strength=.5)
    np.testing.assert_array_equal(protected[0, 0], rgb[0, 0])
    np.testing.assert_array_equal(protected[0, 1], ordinary[0, 1])
    np.testing.assert_array_equal(rgb, before)


def test_vibrance_rejects_invalid_skin_mask():
    with pytest.raises(ValueError, match="skin_mask"):
        color.vibrance(np.zeros((4, 5, 3), np.float32), skin_mask=np.zeros((4, 4)))


def test_skin_mask_strips_match_legacy_pixel_formula():
    rgb = (np.random.default_rng(77).random((137, 31, 3), dtype=np.float32) * 1.4 - .2)[:, ::-1]
    u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    h, s, v = cv2.split(cv2.cvtColor(u8, cv2.COLOR_RGB2HSV))
    hsv = (h <= 25) & (s >= 25) & (s <= 175) & (v >= 40)
    cr, cb = cv2.split(cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb))[1:]
    expected = (hsv & (cb >= 77) & (cb <= 127) &
                (cr >= 130) & (cr <= 185)).astype(np.float32)
    actual = color.skin_mask_from_rgb(rgb)
    np.testing.assert_array_equal(actual, expected)


def test_soft_skin_mask_feathers_float_boundary_without_changing_default():
    rgb = np.array([[[.845, .38, .30], [.72, .38, .30], [.4, .4, .4]]],
                   dtype=np.float32)
    soft = color.skin_mask_from_rgb(rgb, soft=True)
    hard = color.skin_mask_from_rgb(rgb)
    assert soft.dtype == np.float32
    assert np.all((soft >= 0) & (soft <= 1))
    assert 0.0 < float(soft[0, 0]) < 1.0
    np.testing.assert_array_equal(hard, np.array([[0.0, 1.0, 0.0]],
                                                  dtype=np.float32))


def test_skin_mask_conversion_is_row_bounded(monkeypatch):
    original = color.cv2.cvtColor
    heights = []

    def record(rows, code):
        heights.append(rows.shape[0])
        return original(rows, code)

    monkeypatch.setattr(color.cv2, "cvtColor", record)
    actual = color.skin_mask_from_rgb(np.full((193, 17, 3), .4, np.float32))
    assert actual.shape == (193, 17)
    assert heights == [64, 64, 64, 64, 64, 64, 1, 1]


def test_grade_forwards_protection(monkeypatch):
    observed = []

    def wb(rgb, **kwargs):
        observed.append(kwargs["highlight_protect"])
        return rgb

    monkeypatch.setattr(color, "gray_world_wb", wb)
    rgb = np.full((8, 8, 3), .5, dtype=np.float32)
    for settings in [{}, {"wb_highlight_protect": True}]:
        color.color_grade(rgb, do_levels=False, clarity_strength=0,
                          vibrance_strength=0, **settings)
    assert observed == [False, True]


def test_grade_can_enable_adaptive_skin_vibrance_protection(monkeypatch):
    observed = []

    def vibrance(rgb, **kwargs):
        observed.append(kwargs["skin_mask"])
        return rgb

    monkeypatch.setattr(color, "vibrance", vibrance)
    rgb = np.full((8, 8, 3), .5, dtype=np.float32)
    mask = np.ones((8, 8), dtype=np.float32)
    color.color_grade(rgb, skin_mask=mask, do_levels=False,
                      clarity_strength=0, protect_skin_vibrance=True)
    color.color_grade(rgb, skin_mask=mask, do_levels=False,
                      clarity_strength=0, protect_skin_vibrance=False)
    assert observed == [mask, None]


def test_default_unchanged():
    rgb = np.random.default_rng(4).random((20, 30, 3), dtype=np.float32)
    np.testing.assert_array_equal(gray_world_wb(rgb),
                                  gray_world_wb(rgb, highlight_protect=False))


@pytest.mark.parametrize("height", [20, 137])
@pytest.mark.parametrize("mask_dtype", [np.float32, np.float64])
def test_readonly_input_and_skin_mask_match_old_formula(height, mask_dtype):
    rgb = np.random.default_rng(8).random((height, 30, 3), dtype=np.float32)
    mask = np.random.default_rng(9).random((height, 30), dtype=mask_dtype)
    rgb.setflags(write=False)
    mask.setflags(write=False)
    w = 1 - np.clip(mask, 0, 1)
    means = (rgb * w[..., None]).sum(axis=(0, 1)) / (float(w.sum()) + 1e-6)
    gains = np.clip(float(means.mean()) / np.maximum(means, 1e-3), .6, 1.8)
    expected = np.clip(rgb * (1 - .6) + rgb * gains[None, None, :] * .6, 0, 1)
    np.testing.assert_array_equal(gray_world_wb(rgb, mask, .6), expected)
    protected = gray_world_wb(rgb, mask, .6, highlight_protect=True)
    t = np.clip((rgb.max(axis=2) - .70) / .28, 0, 1)
    weight = 1 - t * t * (3 - 2 * t)
    protected_expected = rgb + (expected - rgb) * weight[..., None]
    np.testing.assert_array_equal(protected, protected_expected)
    assert protected.dtype == protected_expected.dtype
    assert np.isfinite(protected).all()
    assert protected.min() >= 0 and protected.max() <= 1


def test_highlights_preserved_and_shadows_keep_correction():
    rgb = np.array([[[.98, .8, .7], [.99, .5, .4], [.3, .2, .1],
                     [.8, .7, .6]]], dtype=np.float32)
    before = rgb.copy()
    baseline = gray_world_wb(rgb, strength=.6)
    actual = gray_world_wb(rgb, strength=.6, highlight_protect=True)
    np.testing.assert_array_equal(actual[:, :2], rgb[:, :2])
    np.testing.assert_allclose(actual[:, 2], baseline[:, 2], atol=3e-8)
    assert np.all(actual >= np.minimum(rgb, baseline) - 1e-7)
    assert np.all(actual <= np.maximum(rgb, baseline) + 1e-7)
    np.testing.assert_array_equal(rgb, before)
    assert actual.dtype == np.float32
    assert not np.shares_memory(actual, rgb)


def test_zero_strength_and_neutral_are_identity():
    rgb = np.random.default_rng(5).random((9, 12, 3), dtype=np.float32)
    np.testing.assert_array_equal(
        gray_world_wb(rgb, strength=0, highlight_protect=True), rgb)
    neutral = np.full((9, 12, 3), .8, dtype=np.float32)
    np.testing.assert_allclose(
        gray_world_wb(neutral, highlight_protect=True), neutral, atol=1e-7)


def test_fade_is_continuous_at_boundaries():
    for edge in [.70, .98]:
        values = np.array([edge - 1e-5, edge, edge + 1e-5], np.float32)
        rgb = np.stack([values, values * .8, values * .6], axis=-1)[None]
        result = gray_world_wb(rgb, highlight_protect=True)
        assert np.max(np.abs(np.diff(result, axis=1))) < 5e-5
