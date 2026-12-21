"""Numerical contracts for the research contrast-preserving shadow curve.

These model-free tests establish bounds and implementation consistency. They
do not establish perceptual quality, natural skin color, or an approved edit.
"""

from __future__ import annotations

import numpy as np
import pytest
from rawglow.core.contrast_shadow_curve import (
    lift_contrast_shadows_uint16,
    validate_contrast_curve,
)

SETTINGS = {
    "toe_end": .08,
    "shoulder_start": .30,
    "highlight": .60,
    "min_slope": .65,
}
REC709 = np.array([.2126, .7152, .0722], dtype=np.float64)
SAFE_MAX = .999 - 4 * np.finfo(np.float32).eps


def _encoded(values):
    return np.rint(np.asarray(values, dtype=np.float64) * 65535).astype(np.uint16)


def _reference(pixels, gain, settings):
    """Independent whole-frame formula; allow one code of rounding error."""
    rgb = pixels.astype(np.float64) / 65535
    y = rgb @ REC709
    toe = np.clip(y / settings["toe_end"], 0, 1)
    shoulder = np.clip(
        (y - settings["shoulder_start"])
        / (settings["highlight"] - settings["shoulder_start"]),
        0,
        1,
    )
    window = toe**2 * (3 - 2 * toe) * (
        1 - shoulder**2 * (3 - 2 * shoulder)
    )
    delta = (
        (gain - 1) / 3 * (1 - settings["min_slope"])
        * (settings["highlight"] - settings["shoulder_start"]) / 1.5
    )
    field = np.ones_like(y)
    nonzero = y > 0
    field[nonzero] = (y[nonzero] + delta * window[nonzero]) / y[nonzero]
    ceiling = np.ones_like(y)
    maximum = rgb.max(axis=2)
    positive = maximum > 0
    ceiling[positive] = np.maximum(1, SAFE_MAX / maximum[positive])
    field = np.minimum(field, ceiling)
    field[y >= settings["highlight"]] = 1
    return np.rint(rgb * field[..., None] * 65535).astype(np.uint16)


def test_validate_returns_exact_float_keys_and_preserves_settings():
    settings = {"toe_end": .1, "shoulder_start": .2, "highlight": .5,
                "min_slope": .7}
    original = settings.copy()
    result = validate_contrast_curve(settings)
    assert result == original
    assert set(result) == set(SETTINGS)
    assert all(type(value) is float for value in result.values())
    assert result is not settings
    assert settings == original


@pytest.mark.parametrize("toe, shoulder, highlight, slope", [
    (.1, .1, .6, .1),
    (.01, .55, .6, .99),
    (.001, .002, .003, .5),
])
def test_valid_boundary_relationships(toe, shoulder, highlight, slope):
    settings = {"toe_end": toe, "shoulder_start": shoulder,
                "highlight": highlight, "min_slope": slope}
    assert validate_contrast_curve(settings) == settings


@pytest.mark.parametrize("gain", [1, 1.25, 2, 4])
@pytest.mark.parametrize("settings", [
    SETTINGS,
    {"toe_end": .15, "shoulder_start": .15, "highlight": .45,
     "min_slope": .3},
    {"toe_end": .002, "shoulder_start": .58, "highlight": .6,
     "min_slope": .99},
])
def test_matches_independent_formula(gain, settings):
    rng = np.random.default_rng(701)
    pixels = rng.integers(0, 65536, (79, 23, 3), dtype=np.uint16)
    pixels[0, :4] = [[0, 0, 0], [65535, 300, 100],
                     [1200, 65535, 0], [65535, 65535, 65535]]
    actual = lift_contrast_shadows_uint16(
        pixels, gain, curve_settings=settings, tile_rows=17,
    )
    expected = _reference(pixels, gain, settings)
    assert actual.dtype == np.uint16 and actual.shape == pixels.shape
    assert np.max(np.abs(actual.astype(np.int32) - expected.astype(np.int32))) <= 1
    assert np.all(actual >= pixels)


@pytest.mark.parametrize("gain", [1, 1.3, 2.75, 4])
@pytest.mark.parametrize("settings", [
    SETTINGS,
    {"toe_end": .10, "shoulder_start": .10, "highlight": .50,
     "min_slope": .05},
    {"toe_end": .01, "shoulder_start": .55, "highlight": .6,
     "min_slope": .98},
])
def test_neutral_axis_monotone_and_slope_bounded_with_quantization(gain, settings):
    codes = np.arange(65536, dtype=np.uint16)
    pixels = np.repeat(codes[None, :, None], 3, axis=2)
    actual = lift_contrast_shadows_uint16(pixels, gain, curve_settings=settings)
    output = actual[0, :, 0].astype(np.int64)
    assert np.diff(output).min() >= 0
    np.testing.assert_array_equal(actual[..., 0], actual[..., 1])
    np.testing.assert_array_equal(actual[..., 0], actual[..., 2])
    # Differences of rounded outputs have at most one code of error.
    stride = 257
    differences = output[stride:] - output[:-stride]
    delta = ((gain - 1) / 3 * (1 - settings["min_slope"])
             * (settings["highlight"] - settings["shoulder_start"]) / 1.5)
    max_slope = 1 + delta * 1.5 / settings["toe_end"]
    assert differences.min() >= settings["min_slope"] * stride - 1 - 1e-9
    assert differences.max() <= max_slope * stride + 1 + 1e-9
    np.testing.assert_array_equal(actual[:, :1], pixels[:, :1])
    high = codes.astype(np.float64) / 65535 >= settings["highlight"]
    np.testing.assert_array_equal(actual[:, high], pixels[:, high])


def test_middle_plateau_preserves_gray_brightness_differences():
    # The window is exactly one here, so the curve adds a constant, not a
    # flattening shoulder. Compare integer differences with a one-code bound.
    codes = np.arange(7000, 18000, 137, dtype=np.uint16)
    pixels = np.repeat(codes[None, :, None], 3, axis=2)
    actual = lift_contrast_shadows_uint16(pixels, 4, curve_settings=SETTINGS)
    differences = np.diff(actual[0, :, 0].astype(np.int32))
    np.testing.assert_array_equal(differences, np.diff(codes.astype(np.int32)))
    assert np.all(actual > pixels)


def test_shared_encoded_rgb_gain_retains_channel_ratios_with_rounding():
    pixels = _encoded([[[.06, .03, .015], [.19, .11, .08],
                        [.9, .02, .01], [.02, .03, .18]]])
    actual = lift_contrast_shadows_uint16(pixels, 4, curve_settings=SETTINGS)
    assert np.all(actual > pixels)
    source = pixels.astype(np.float64)
    output = actual.astype(np.float64)
    for first, second in ((0, 1), (0, 2), (1, 2)):
        cross_error = np.abs(
            output[..., first] * source[..., second]
            - output[..., second] * source[..., first]
        )
        quantization_bound = .5 * (source[..., first] + source[..., second]) + 1
        assert np.all(cross_error <= quantization_bound)


def test_rec709_bright_green_counterexample_is_protected():
    pixels = np.array([[[0, 55000, 0], [0, 60000, 0]]], dtype=np.uint16)
    normalized = pixels.astype(np.float64) / 65535
    assert np.all(normalized @ REC709 >= .6)
    # A BT.601 threshold would incorrectly regard these as editable shadows.
    assert np.all(normalized @ np.array([.299, .587, .114]) < .6)
    actual = lift_contrast_shadows_uint16(pixels, 4, curve_settings=SETTINGS)
    np.testing.assert_array_equal(actual, pixels)


def test_saturated_and_already_near_bright_color_pixels_remain_exact():
    pixels = np.array([[[65535, 800, 300], [65530, 400, 200],
                        [65471, 1200, 600], [300, 700, 65535],
                        [65535, 65535, 65535], [0, 0, 0]]], dtype=np.uint16)
    actual = lift_contrast_shadows_uint16(pixels, 4, curve_settings=SETTINGS)
    np.testing.assert_array_equal(actual, pixels)


def test_lifted_source_never_crosses_near_saturation_safety_ceiling():
    pixels = _encoded([[[.98, .015, .008], [.01, .015, .98],
                        [.995, .01, .005], [.15, .07, .03]]])
    actual = lift_contrast_shadows_uint16(pixels, 4, curve_settings=SETTINGS)
    safe_code = int(np.rint(SAFE_MAX * 65535))
    assert np.all(actual.max(axis=2) <= safe_code)
    assert np.all(actual >= pixels)
    assert np.any(actual > pixels)


@pytest.mark.parametrize("gain", [1, 1.7, 4])
@pytest.mark.parametrize("tile_rows", [1, 7, 64, 65, 137, 300])
def test_tiling_is_bit_exact_and_source_stays_readonly(gain, tile_rows):
    rng = np.random.default_rng(729)
    pixels = rng.integers(0, 65536, (137, 19, 3), dtype=np.uint16)
    original = pixels.copy()
    pixels.flags.writeable = False
    expected = lift_contrast_shadows_uint16(
        pixels, gain, curve_settings=SETTINGS, tile_rows=137,
    )
    actual = lift_contrast_shadows_uint16(
        pixels, gain, curve_settings=SETTINGS, tile_rows=tile_rows,
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pixels, original)
    assert pixels.flags.writeable is False
    assert not np.shares_memory(actual, pixels)


def test_noncontiguous_input_matches_contiguous_copy_without_mutation():
    pixels = np.random.default_rng(737).integers(
        0, 65536, (67, 38, 3), dtype=np.uint16,
    )[::-1, ::2]
    assert not pixels.flags.c_contiguous
    original = pixels.copy()
    pixels.flags.writeable = False
    actual = lift_contrast_shadows_uint16(
        pixels, 2.2, curve_settings=SETTINGS, tile_rows=5,
    )
    expected = lift_contrast_shadows_uint16(
        original, 2.2, curve_settings=SETTINGS, tile_rows=67,
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pixels, original)


def test_gain_one_is_a_distinct_exact_copy():
    pixels = np.random.default_rng(751).integers(
        0, 65536, (65, 7, 3), dtype=np.uint16,
    )
    actual = lift_contrast_shadows_uint16(pixels, 1, curve_settings=SETTINGS)
    np.testing.assert_array_equal(actual, pixels)
    assert not np.shares_memory(actual, pixels)


def test_strength_is_monotone_for_every_channel():
    pixels = np.random.default_rng(757).integers(
        0, 65536, (71, 23, 3), dtype=np.uint16,
    )
    previous = pixels
    for gain in (1, 1.1, 1.5, 2, 3, 4):
        actual = lift_contrast_shadows_uint16(pixels, gain, curve_settings=SETTINGS)
        assert np.all(actual >= previous)
        previous = actual


@pytest.mark.parametrize("settings", [
    None, [], "curve", {},
    {key: value for key, value in SETTINGS.items() if key != "toe_end"},
    dict(SETTINGS, unexpected=.1),
])
def test_settings_require_all_and_only_declared_keys(settings):
    with pytest.raises(ValueError):
        validate_contrast_curve(settings)
    # Validation is mandatory even for the otherwise exact identity branch.
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(
            np.zeros((1, 1, 3), dtype=np.uint16), 1, curve_settings=settings,
        )


@pytest.mark.parametrize("key", list(SETTINGS))
@pytest.mark.parametrize("value", [True, False, np.bool_(True), None, "0.1",
                                   np.nan, np.inf, -np.inf, [0.1], 1+2j])
def test_nonfinite_nonnumeric_or_boolean_setting_is_rejected(key, value):
    settings = dict(SETTINGS, **{key: value})
    with pytest.raises(ValueError):
        validate_contrast_curve(settings)
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(
            np.zeros((1, 1, 3), dtype=np.uint16), 1, curve_settings=settings,
        )


@pytest.mark.parametrize("key", list(SETTINGS))
def test_unrepresentable_python_integer_setting_has_a_validation_error(key):
    settings = dict(SETTINGS, **{key: 10**1000})
    with pytest.raises(ValueError):
        validate_contrast_curve(settings)


@pytest.mark.parametrize("overrides", [
    {"toe_end": 0}, {"toe_end": -.01}, {"toe_end": .31},
    {"shoulder_start": 0}, {"shoulder_start": .07},
    {"shoulder_start": .6}, {"shoulder_start": .7},
    {"highlight": .3}, {"highlight": .2}, {"highlight": .60001},
    {"highlight": 0}, {"min_slope": 0}, {"min_slope": -.01},
    {"min_slope": 1}, {"min_slope": 1.01},
])
def test_invalid_curve_order_or_bounds_are_rejected(overrides):
    settings = dict(SETTINGS, **overrides)
    with pytest.raises(ValueError):
        validate_contrast_curve(settings)
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(
            np.zeros((1, 1, 3), dtype=np.uint16), 1, curve_settings=settings,
        )


@pytest.mark.parametrize("gain", [True, False, np.bool_(True), None, "2", [],
                                  np.nan, np.inf, -np.inf, .99, 4.01, 1+2j])
def test_invalid_gain_is_rejected(gain):
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(
            np.zeros((1, 1, 3), dtype=np.uint16), gain, curve_settings=SETTINGS,
        )


def test_unrepresentable_python_integer_gain_has_a_validation_error():
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(
            np.zeros((1, 1, 3), dtype=np.uint16), 10**1000,
            curve_settings=SETTINGS,
        )


@pytest.mark.parametrize("tile_rows", [0, -1, True, False, np.bool_(True),
                                       1.0, "64", None, np.nan, np.inf])
def test_invalid_tile_rows_is_rejected_on_identity_branch(tile_rows):
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(
            np.zeros((1, 1, 3), dtype=np.uint16), 1,
            curve_settings=SETTINGS, tile_rows=tile_rows,
        )


@pytest.mark.parametrize("pixels", [
    None, [[[0, 0, 0]]],
    np.zeros((1, 1, 3), dtype=np.uint8),
    np.zeros((1, 1, 3), dtype=np.float32),
    np.zeros((1, 1, 3), dtype=np.int16),
    np.zeros((0, 1, 3), dtype=np.uint16),
    np.zeros((1, 0, 3), dtype=np.uint16),
    np.zeros((1, 1), dtype=np.uint16),
    np.zeros((1, 1, 1), dtype=np.uint16),
    np.zeros((1, 1, 4), dtype=np.uint16),
    np.zeros((1, 1, 1, 3), dtype=np.uint16),
])
def test_invalid_pixels_are_rejected_even_when_gain_is_one(pixels):
    with pytest.raises(ValueError):
        lift_contrast_shadows_uint16(pixels, 1, curve_settings=SETTINGS)
