"""Noise/detail tradeoffs on known signals; these are not photographic approval."""
import numpy as np
import pytest

from rawglow import look
from rawglow.shadow_denoise import (
    SHADOW_DENOISE_V1 as PARAMS,
)
from rawglow.shadow_denoise import (
    denoise_shadows,
    validate_shadow_denoise,
)


def fixture(seed=42, size=192):
    rng = np.random.default_rng(seed)
    clean = np.empty((size, size, 3), np.float32)
    clean[:] = [.43, .035, .028]  # moderately chromatic skin-like colour
    noisy = clean + rng.normal(0, [.012, .006, .006], clean.shape).astype(np.float32)
    return clean, noisy, np.full((size, size), .035, np.float32)


def run(lab, y, **kwargs):
    l, ab, audit = denoise_shadows(lab[..., 0], lab[..., 1:], y, PARAMS, **kwargs)
    return np.dstack((l, ab)), audit


@pytest.mark.parametrize("update", [
    {"version": True}, {"version": 2}, {"luminance_strength": float("nan")},
    {"chroma_strength": True}, {"chroma_strength": .9}, {"luminance_sigma_px": 0},
    {"chroma_sigma_px": 2.1}, {"shadow_full": .3}, {"shadow_end": .6},
])
def test_bad_parameters_refused(update):
    with pytest.raises(ValueError):
        validate_shadow_denoise({**PARAMS, **update})


def test_complete_parameters_and_none():
    assert validate_shadow_denoise(None) is None
    assert validate_shadow_denoise(PARAMS) == PARAMS
    with pytest.raises(ValueError, match="complete"):
        validate_shadow_denoise({"version": 1})


def test_noise_error_reduced_without_mean_skin_colour_shift():
    clean, noisy, y = fixture()
    source = noisy.copy()
    out, audit = run(noisy, y)
    error = np.sqrt(np.mean((out - clean) ** 2, axis=(0, 1)))
    initial = np.sqrt(np.mean((noisy - clean) ** 2, axis=(0, 1)))
    assert np.all(error < initial * np.array([.85, .75, .75]))
    assert np.max(np.abs(out.mean((0, 1)) - noisy.mean((0, 1)))) < 1e-4
    # Do not erase all residual grain, even on a uniform synthetic patch.
    assert np.all(error > .35 * initial)
    assert np.array_equal(noisy, source)
    assert audit["quality_approved"] is False
    assert np.count_nonzero(audit["noise_sigma_Lab_by_source_band"]) == 3


def test_noiseless_skin_gradient_and_seams_unchanged():
    clean, _, y = fixture()
    clean[..., 0] += np.linspace(-.03, .03, clean.shape[1], dtype=np.float32)
    clean[:, 80:83, 0] -= .06  # thin dark seam/eyelash-like structure
    clean[:, 95:, 1:] += [.015, -.025]  # chromatic edge, no luminance guidance
    out, _ = run(clean, y)
    assert np.max(np.abs(out - clean)) < 1e-6


def test_noisy_cloth_weave_and_thin_lines_retain_contrast():
    clean, noisy, y = fixture()
    xx = np.arange(clean.shape[1], dtype=np.float32)
    weave = .04 * np.sin(2 * np.pi * xx / 6)
    clean[..., 0] += weave
    noisy[..., 0] += weave
    clean[80:82, :, 0] -= .08
    noisy[80:82, :, 0] -= .08
    out, _ = run(noisy, y)
    profile = out[10:60, :, 0].mean(0) - .43
    amplitude = 2 * float(np.mean(profile * np.sin(2 * np.pi * xx / 6)))
    assert amplitude > .04 * .95
    assert out[78, :, 0].mean() - out[80, :, 0].mean() > .08 * .90
    assert np.mean((out - clean) ** 2) < np.mean((noisy - clean) ** 2)


def test_resolvable_skin_pore_contrast_is_not_flattened():
    clean, _, y = fixture()
    pores = np.zeros(clean.shape[:2], bool)
    pores[8::16, 8::16] = True
    clean[pores, 0] -= .06
    noisy = clean + np.random.default_rng(91).normal(0, .006, clean.shape).astype(np.float32)
    out, _ = run(noisy, y)
    contrast = out[..., 0][~pores].mean() - out[..., 0][pores].mean()
    assert contrast > .06 * .90
    assert np.mean((out[..., 0][~pores] - .43) ** 2) < np.mean(
        (noisy[..., 0][~pores] - .43) ** 2)


def test_bright_pixels_are_exact_and_shadow_strength_fades_smoothly():
    _, noisy, y = fixture()
    y[:, 150:] = .5
    y[:, 80:150] = np.linspace(.06, .28, 70)
    out, _ = run(noisy, y)
    assert np.array_equal(out[:, 150:], noisy[:, 150:])
    # Continuous gate, not a fixed person mask or a hard lightness cutoff.
    assert np.mean(np.abs(out[:, 80:100] - noisy[:, 80:100])) > 0
    assert np.mean(np.abs(out[:, 130:149] - noisy[:, 130:149])) < .15 * np.mean(
        np.abs(out[:, 80:100] - noisy[:, 80:100]))


def test_noisy_equal_lightness_colour_boundary_does_not_bleed():
    clean, noisy, y = fixture()
    clean[:, 96:, 1:] = [-.04, .02]
    noisy[:, 96:, 1:] += np.array([-.075, -.008], np.float32)
    out, _ = run(noisy, y)
    for x in (94, 95, 96, 97):
        assert np.max(np.abs((out[:, x, 1:] - clean[:, x, 1:]).mean(0))) < .0015


def test_tiles_are_pixel_identical_and_zero_strength_is_identity():
    _, noisy, y = fixture(size=193)
    full, _ = run(noisy, y)
    tiled, _ = run(noisy, y, tile_rows=17)
    np.testing.assert_array_equal(full, tiled)
    l, ab, audit = denoise_shadows(noisy[..., 0], noisy[..., 1:], y,
                                 {**PARAMS, "luminance_strength": 0., "chroma_strength": 0.})
    assert np.array_equal(np.dstack((l, ab)), noisy)
    assert audit["mean_absolute_change_Lab"] == [0., 0., 0.]


def test_small_unsupported_image_is_not_denoised():
    _, noisy, y = fixture(size=12)
    out, audit = run(noisy, y)
    assert np.array_equal(out, noisy)
    assert not np.any(audit["noise_sigma_Lab_by_source_band"])


def test_shape_dtype_nonfinite_and_tile_validation():
    _, noisy, y = fixture(size=16)
    for l, ab, source in [(noisy[..., 0].astype(np.float64), noisy[..., 1:], y),
                           (noisy[..., 0], noisy[..., 1:], y - 1),
                           (noisy[..., 0], noisy[..., 1:], y[:-1]),
                           (noisy[..., 0] * np.nan, noisy[..., 1:], y)]:
        with pytest.raises(ValueError):
            denoise_shadows(l, ab, source, PARAMS)
    with pytest.raises(ValueError):
        run(noisy, y, tile_rows=0)


def test_look_opt_in_does_not_whiten_skin_or_modify_source():
    _, noisy, _ = fixture()
    rgb = np.rint(look.srgb_encode(look._to_linear(noisy)) * 65535).astype(np.uint16)
    original = rgb.copy()
    params = {**look.LOOK_V1, "chroma_denoise_threshold": 0., "contrast": 0.,
              "clarity": 0., "shadow_lift_ev": 0., "cloud_clarity": 0.,
              "sky": 0., "vibrance": 0.}
    plain, plain_audit = look.apply_look(rgb, params)
    out, audit = look.apply_look(rgb, params, shadow_denoise=PARAMS)
    l_before = look._to_lab(look.srgb_decode(plain.astype(np.float32) / 65535))
    l_after = look._to_lab(look.srgb_decode(out.astype(np.float32) / 65535))
    assert l_after[..., 0].std() < .9 * l_before[..., 0].std()
    assert np.max(np.abs(l_after.mean((0, 1)) - l_before.mean((0, 1)))) < .0002
    assert "shadow_denoise" not in plain_audit and audit["shadow_denoise"]["params"] == PARAMS
    assert np.array_equal(rgb, original)


def test_zero_strength_keeps_entire_finished_look_pixel_identical():
    _, noisy, _ = fixture(size=96)
    rgb = np.rint(look.srgb_encode(look._to_linear(noisy)) * 65535).astype(np.uint16)
    before, _ = look.apply_look(rgb, look.LOOK_V1, reference_median=.2)
    after, _ = look.apply_look(rgb, look.LOOK_V1, reference_median=.2,
                              shadow_denoise={**PARAMS, "luminance_strength": 0.,
                                              "chroma_strength": 0.})
    np.testing.assert_array_equal(before, after)


def test_neutral_shadow_grain_is_not_coloured():
    rng = np.random.default_rng(70)
    grey = np.clip(rng.normal(9000, 300, (160, 160)), 0, 65535).astype(np.uint16)
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    out, _ = look.apply_look(rgb, look.LOOK_V1, shadow_denoise=PARAMS)
    assert out.shape == rgb.shape and out.dtype == np.uint16
    assert np.max(np.abs(out.astype(np.int32) - out[..., :1].astype(np.int32))) <= 2
