import numpy as np
import pytest
from rawglow.studio_color import (
    compress_adaptive_highlights,
    lift_masked_shadows,
    lift_scene_shadows,
)


def test_adaptive_highlights_compress_bright_scene_and_preserve_midtones():
    rgb = np.full((96, 128, 3), .35, dtype=np.float32)
    rgb[:32] = [.96, .93, .90]
    rgb[32:64] = [.55, .53, .51]
    original = rgb.copy()
    out = compress_adaptive_highlights(rgb)
    np.testing.assert_array_equal(rgb, original)
    np.testing.assert_array_equal(out[64:], rgb[64:])
    np.testing.assert_array_equal(out[32:64], rgb[32:64])
    assert float(out[:32].mean()) < float(rgb[:32].mean())
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


def test_adaptive_highlights_dark_scene_and_small_specular_are_noop():
    dark = np.full((96, 128, 3), .30, dtype=np.float32)
    dark[:2, :2] = 1
    out = compress_adaptive_highlights(dark)
    np.testing.assert_array_equal(out, dark)


def test_highlight_active_gate_preserves_sub_epsilon_shadows_exactly():
    rgb = np.full((65, 8, 3), .95, np.float32)
    rgb[-1] = [1e-8, 1e-9, 0]
    rgb.flags.writeable = False
    out = compress_adaptive_highlights(rgb)
    np.testing.assert_array_equal(out[-1], rgb[-1])
    assert np.all(out[0] < rgb[0])
    assert not np.shares_memory(out, rgb)


def test_highlight_gate_rejects_bright_scene_with_tiny_specular():
    rgb = np.full((100, 100, 3), .65, np.float32)
    rgb[:2, :2] = 1
    np.testing.assert_array_equal(compress_adaptive_highlights(rgb), rgb)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -.01, 1.01])
def test_highlight_validates_last_strip_even_when_disabled(bad):
    rgb = np.zeros((65, 2, 3), np.float32)
    rgb[-1, 0, 0] = bad
    with pytest.raises(ValueError, match='float32'):
        compress_adaptive_highlights(rgb, strength=0)


def test_highlight_rejects_empty_image():
    with pytest.raises(ValueError, match='float32'):
        compress_adaptive_highlights(np.zeros((0, 8, 3), np.float32))


def test_highlight_monotonic_ramp_and_color_ratios():
    ramp = np.linspace(0, 1, 4096, dtype=np.float32)[None, :, None]
    rgb = np.repeat(ramp, 3, axis=2)
    out = compress_adaptive_highlights(rgb, min_scene_luma=0)
    assert np.min(np.diff(out[0, :, 0])) >= 0
    np.testing.assert_array_equal(out[rgb <= .6], rgb[rgb <= .6])
    color = np.full((65, 8, 3), [.98, .9, .84], np.float32)
    corrected = compress_adaptive_highlights(color)
    ratios = corrected / color
    np.testing.assert_allclose(ratios[..., 0], ratios[..., 1], atol=1e-7)
    np.testing.assert_allclose(ratios[..., 0], ratios[..., 2], atol=1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": -0.01},
        {"threshold": 1.0},
        {"strength": -0.1},
        {"detect_threshold": .5},
        {"min_highlight_fraction": 1.1},
        {"min_scene_luma": -0.1},
    ],
)
def test_adaptive_highlights_reject_invalid_parameters(kwargs):
    with pytest.raises(ValueError, match="highlight|threshold|strength|detect|min_scene"):
        compress_adaptive_highlights(np.zeros((4, 4, 3), np.float32), **kwargs)


@pytest.mark.parametrize("gain", [1, 1.473072201013565, 1.7417612373828888, 4])
def test_rational_curve_exact_diagnostic_formula(gain):
    rng = np.random.default_rng(29)
    rgb = rng.random((137, 91, 3), dtype=np.float32)
    alpha = rng.random((137, 91), dtype=np.float32)
    alpha[:64] = 0
    lifted = rgb*(gain/(1+(gain-1)*rgb.max(axis=2, keepdims=True)))
    expected = rgb+(lifted-rgb)*alpha[...,None]
    actual = lift_masked_shadows(rgb, alpha, gain, curve="rational")
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[:64], rgb[:64])
    assert actual.min() >= 0 and actual.max() <= 1


def test_edge_safe_guard_does_not_lift_soft_matte_background():
    """A bright background in a soft matte must not acquire a halo."""
    h, w = 96, 128
    yy, xx = np.mgrid[:h, :w]
    ellipse = ((xx - 64) / 30) ** 2 + ((yy - 48) / 36) ** 2
    alpha = np.clip(1 - (ellipse - .78) / .22, 0, 1).astype(np.float32)
    alpha[ellipse < .78] = 1
    rgb = np.full((h, w, 3), [.52, .48, .43], dtype=np.float32)
    rgb[alpha >= .9] = [.12, .09, .075]
    source = rgb.copy()
    out = lift_masked_shadows(rgb, alpha, 4, curve="rational",
                              edge_safe=True)
    lum = np.array([.299, .587, .114], dtype=np.float32)
    edge = (alpha >= .05) & (alpha <= .9)
    background = alpha < .05
    subject = alpha >= .9
    # The confident background is bit-exact and the transition never exceeds
    # it; the dark subject still receives a visible lift.
    np.testing.assert_array_equal(rgb, source)
    np.testing.assert_array_equal(out[background], rgb[background])
    np.testing.assert_array_equal(out[edge], rgb[edge])
    assert float((out @ lum)[subject].mean()) > float((rgb @ lum)[subject].mean())
    assert float((out @ lum)[edge].max()) <= float((rgb @ lum)[background].mean()) + 1e-6


@pytest.mark.parametrize("curve", ["shadow", "rational"])
def test_edge_safe_confidence_threshold_has_no_interior_step(curve):
    rgb = np.full((96, 160, 3), .2, np.float32)
    rgb[:, :64] = .8
    alpha = np.ones((96, 160), np.float32)
    alpha[:, :64] = 0
    alpha[:, 64:67] = [.8999, .9, .9001]
    result = lift_masked_shadows(rgb, alpha, 1.5, curve=curve, edge_safe=True)
    np.testing.assert_array_equal(result[:, :66], rgb[:, :66])
    assert np.max(np.abs(result[:, 66]-result[:, 65])) < 1e-5
    assert result[:, 80].mean() > rgb[:, 80].mean()


@pytest.mark.parametrize("level", [.35, .45, .50, .55, .58])
@pytest.mark.parametrize("gain", [1.392, 2.6, 4.])
@pytest.mark.parametrize("curve", ["shadow", "rational"])
def test_edge_safe_luminance_shoulder_never_reverses_gray_order(level, gain, curve):
    source = np.full((512, 100, 3), .8, np.float32)
    alpha = np.zeros((512, 100), np.float32)
    alpha[:, 50:] = 1
    source[:, 50:] = level
    ramp = np.linspace(.01, .75, 512, dtype=np.float32)
    source[:, 75] = ramp[:, None]
    result = lift_masked_shadows(source, alpha, gain, curve=curve, edge_safe=True)
    assert np.diff(result[:, 75, 0]).min() >= -2e-7
    np.testing.assert_array_equal(result[:, :50], source[:, :50])
    np.testing.assert_array_equal(result[ramp >= .6, 75], source[ramp >= .6, 75])


def test_edge_safe_ambiguous_scene_is_conservative_noop():
    rgb = np.full((32, 32, 3), .20, dtype=np.float32)
    alpha = np.zeros((32, 32), dtype=np.float32)
    alpha[8:24, 8:24] = 1
    out = lift_masked_shadows(rgb, alpha, 4, curve="rational",
                              edge_safe=True)
    np.testing.assert_array_equal(out, rgb)


def test_rational_curve_gray_ramp_monotonic_and_preserves_endpoints():
    ramp = np.linspace(0,1,65536,dtype=np.float32)[None,:,None]
    rgb = np.repeat(ramp,3,axis=2)
    out = lift_masked_shadows(rgb,np.ones(rgb.shape[:2],np.float32),4,curve="rational")
    assert np.diff(out[0,:,0]).min() >= 0
    np.testing.assert_array_equal(out[:,[0,-1]],rgb[:,[0,-1]])


def test_unknown_curve_rejected():
    with pytest.raises(ValueError, match="curve"):
        lift_masked_shadows(np.zeros((1,1,3),np.float32),np.zeros((1,1),np.float32),curve="unknown")
    with pytest.raises(ValueError, match="edge_safe"):
        lift_masked_shadows(np.zeros((1,1,3),np.float32),np.zeros((1,1),np.float32),edge_safe=1)


@pytest.mark.parametrize("gain", [1.569945412754751, 1.473072201013565, 1.7417612373828888])
@pytest.mark.parametrize("alpha", [0, .25, .5, 1])
def test_rational_noninteger_gain_white_remains_in_range(gain, alpha):
    rgb = np.array([[[1,1,1], [1,.99,.98], [.99999994]*3]],np.float32)
    out = lift_masked_shadows(rgb,np.full((1,3),alpha,np.float32),gain,curve="rational")
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    np.testing.assert_array_equal(out[0,0],rgb[0,0])


@pytest.mark.parametrize("gain", [1, 1.5, 4])
def test_masked_lift_matches_reference_and_preserves_source(gain):
    rng = np.random.default_rng(5)
    rgb = rng.random((137, 91, 3), dtype=np.float32)
    alpha = rng.random((137, 91), dtype=np.float32)
    alpha[:65] = 0
    alpha[80:100] = 1
    expected = rgb + (lift_scene_shadows(rgb, gain)-rgb)*alpha[..., None]
    rgb.flags.writeable = False
    alpha.flags.writeable = False
    actual = lift_masked_shadows(rgb, alpha, gain)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[:65], rgb[:65])
    assert not np.shares_memory(actual, rgb)
    assert np.isfinite(actual).all() and actual.min() >= 0 and actual.max() <= 1


@pytest.mark.parametrize("value", [-.01, 1.01, np.nan, np.inf])
def test_masked_lift_rejects_invalid_alpha_in_last_strip(value):
    rgb = np.zeros((65, 4, 3), np.float32)
    alpha = np.zeros((65, 4), np.float32)
    alpha[-1, 0] = value
    with pytest.raises(ValueError, match="alpha"):
        lift_masked_shadows(rgb, alpha, 1.5)


def test_masked_lift_rejects_shape_and_integer_mask():
    rgb = np.zeros((65, 4, 3), np.float32)
    for alpha in (np.zeros((65, 4, 1), np.float32), np.zeros((65, 4), np.uint8)):
        with pytest.raises(ValueError, match="alpha"):
            lift_masked_shadows(rgb, alpha)


@pytest.mark.parametrize("gain", [1.5, 2, 4])
@pytest.mark.parametrize("height", [1, 64, 65, 137])
def test_strip_lift_exact_previous_formula(gain, height):
    rgb = np.random.default_rng(52).random((height, 91, 3), dtype=np.float32)
    original = rgb.copy()
    lum = rgb[..., 0]*.299 + rgb[..., 1]*.587 + rgb[..., 2]*.114
    fade = np.clip(1-lum/.6, 0, 1)
    field = 1+(gain-1)*fade*fade
    field = np.minimum(field, 1/np.maximum(rgb.max(axis=2), 1e-6))
    expected = np.clip(rgb*field[..., None], 0, 1).astype(np.float32)
    rgb.flags.writeable = False
    actual = lift_scene_shadows(rgb, gain)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(rgb, original)
    assert not np.shares_memory(actual, rgb)


@pytest.mark.parametrize("gain", [1, 2, 4])
def test_gray_ramp_keeps_order_black_and_highlights(gain):
    gray = np.linspace(0, 1, 65536, dtype=np.float32)
    image = np.repeat(gray[None, :, None], 3, axis=2)
    output = lift_scene_shadows(image, gain)
    assert np.diff(output[0, :, 0]).min() >= -2e-7
    assert output[0, 0, 0] == 0
    np.testing.assert_array_equal(output[:, gray >= .6], image[:, gray >= .6])
    if gain == 1:
        np.testing.assert_array_equal(output, image)


def test_lift_preserves_input_and_channel_ratios():
    image = np.array([[[.06, .03, .015], [.9, .05, .02]]], dtype=np.float32)
    original = image.copy()
    output = lift_scene_shadows(image, 4)
    np.testing.assert_array_equal(image, original)
    assert output.dtype == np.float32 and output.max() <= 1
    assert np.all(output >= image)
    ratios = output / image
    np.testing.assert_allclose(ratios, np.repeat(ratios[:, :, :1], 3, axis=2), atol=1e-6)


@pytest.mark.parametrize("gain", [0, 4.01, np.nan, np.inf])
def test_invalid_gain_rejected(gain):
    with pytest.raises(ValueError, match="gain"):
        lift_scene_shadows(np.zeros((2, 2, 3), np.float32), gain)


def test_invalid_pixels_rejected():
    for image in (np.zeros((2, 2, 3), np.uint8), np.full((2, 2, 3), np.nan, np.float32)):
        with pytest.raises(ValueError, match="float32"):
            lift_scene_shadows(image, 2)


@pytest.mark.parametrize("gain", [1, 1.25, 1.8, 4])
def test_soft_gamut_preserves_ratios_highlights_and_channel_headroom(gain):
    image = np.random.default_rng(82).random((65, 401, 3), dtype=np.float32)
    source = image.copy()
    out = lift_scene_shadows(image, gain, soft_gamut=True)
    np.testing.assert_array_equal(image, source)
    assert np.all(out >= source)
    assert np.isfinite(out).all() and out.max() <= 1
    maximum = image.max(axis=2)
    assert not np.any((maximum < .999) & (out.max(axis=2) >= .999))
    np.testing.assert_array_equal(out[maximum >= .999], image[maximum >= .999])
    lum = image[..., 0]*.299 + image[..., 1]*.587 + image[..., 2]*.114
    np.testing.assert_array_equal(out[lum >= .6], image[lum >= .6])
    np.testing.assert_allclose(out / out.sum(axis=2, keepdims=True),
                               image / image.sum(axis=2, keepdims=True), atol=2e-7)
    if gain == 1:
        np.testing.assert_array_equal(out, image)


def test_soft_gamut_retains_neutral_curve_and_rejects_non_boolean_option():
    ramp = np.linspace(0, 1, 65536, dtype=np.float32)
    image = np.repeat(ramp[None, :, None], 3, axis=2)
    actual = lift_scene_shadows(image, 4, soft_gamut=True)
    np.testing.assert_array_equal(actual, lift_scene_shadows(image, 4))
    for invalid in ("false", None, 1):
        with pytest.raises(ValueError, match="soft_gamut"):
            lift_scene_shadows(image, soft_gamut=invalid)


@pytest.mark.parametrize("gain", [1, 1.15, 1.3, 1.5, 4])
@pytest.mark.parametrize("soft_gamut", [False, True])
@pytest.mark.parametrize("tile_rows", [1, 17, 64])
def test_uint16_export_matches_previous_float_pipeline(gain, soft_gamut, tile_rows):
    from rawglow.studio_color import lift_scene_shadows_uint16

    pixels = np.random.default_rng(190).integers(0, 65536, (131, 37, 3), dtype=np.uint16)
    pixels[0, :4] = [[0, 0, 0], [65535, 65535, 65535],
                     [65534, 1, 1234], [1, 65535, 2]]
    pixels = pixels[:, ::-1]  # Non-contiguous read-only input.
    original = pixels.copy()
    pixels.flags.writeable = False
    expected = np.round(lift_scene_shadows(
        pixels.astype(np.float32) / 65535, gain, soft_gamut=soft_gamut
    ) * 65535).astype(np.uint16)
    actual = lift_scene_shadows_uint16(
        pixels, gain, soft_gamut=soft_gamut, tile_rows=tile_rows)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pixels, original)
    assert not np.shares_memory(actual, pixels)


@pytest.mark.parametrize("gain", [1.15, 1.3, 1.5, 4])
def test_uint16_identity_and_gray_ramp_cover_every_code(gain):
    from rawglow.studio_color import lift_scene_shadows_uint16

    ramp = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    pixels = np.repeat(ramp[..., None], 3, axis=2)
    np.testing.assert_array_equal(lift_scene_shadows_uint16(pixels), pixels)
    actual = lift_scene_shadows_uint16(pixels, gain, soft_gamut=True, tile_rows=63)
    expected = np.round(lift_scene_shadows(
        pixels.astype(np.float32) / 65535, gain, soft_gamut=True
    ) * 65535).astype(np.uint16)
    np.testing.assert_array_equal(actual, expected)
    differences = np.diff(actual[..., 0].astype(np.int32).ravel())
    if gain < 4:
        assert differences.min() >= 0
    else:
        # Preserve the previous float32 curve, including its one-code rounding
        # reversal at input 26851. Do not claim strict uint16 monotonicity here.
        np.testing.assert_array_equal(np.flatnonzero(differences < 0), [26851])
        assert differences[26851] == -1


def test_uint16_float_work_is_row_bounded(monkeypatch):
    from rawglow import studio_color

    original = studio_color.lift_scene_shadows
    shapes = []

    def inspect(strip, *args, **kwargs):
        shapes.append(strip.shape)
        assert strip.dtype == np.float32 and strip.shape[0] <= 17
        return original(strip, *args, **kwargs)

    monkeypatch.setattr(studio_color, "lift_scene_shadows", inspect)
    source = np.full((131, 37, 3), 10000, np.uint16)
    studio_color.lift_scene_shadows_uint16(source, 1.3, tile_rows=17)
    assert sum(shape[0] for shape in shapes) == 131


@pytest.mark.parametrize("options", [
    {"gain": True}, {"gain": np.nan}, {"gain": 0}, {"gain": 4.1}, {"gain": "1.3"},
    {"tile_rows": 0}, {"tile_rows": True}, {"tile_rows": 1.5},
    {"soft_gamut": 1},
])
def test_uint16_export_rejects_invalid_options_even_for_identity(options):
    from rawglow.studio_color import lift_scene_shadows_uint16

    with pytest.raises(ValueError):
        lift_scene_shadows_uint16(np.zeros((2, 2, 3), np.uint16), **options)


@pytest.mark.parametrize("shape,dtype", [
    ((0, 2, 3), np.uint16), ((2, 0, 3), np.uint16),
    ((2, 2), np.uint16), ((2, 2, 4), np.uint16),
    ((2, 2, 3), np.float32), ((2, 2, 3), np.uint8),
])
def test_uint16_export_rejects_non_rgb_input(shape, dtype):
    from rawglow.studio_color import lift_scene_shadows_uint16

    with pytest.raises(ValueError, match="uint16"):
        lift_scene_shadows_uint16(np.zeros(shape, dtype))
