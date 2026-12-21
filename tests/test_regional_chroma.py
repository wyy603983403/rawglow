"""Research candidate contracts; synthetic results are not photographic approval."""
import numpy as np
import pytest

from rawglow.regional_chroma import denoise_regional, estimate_grid


def scene(seed=7):
    rng = np.random.default_rng(seed)
    light = np.full((256, 512), .3, np.float32)
    light[:, 256:] = .8
    chroma = np.full((*light.shape, 2), (.03, .02), np.float32)
    noise = rng.normal(size=chroma.shape).astype(np.float32)
    noise[:, :256] *= .002
    noise[:, 256:] *= .009
    return light, chroma + noise


def test_recovers_distinct_local_noise_without_reference():
    light, ab = scene()
    _, variance, counts = estimate_grid(ab, light, cell=64)
    # Interior grid nodes see only their own illumination/noise population.
    assert np.sqrt(variance[2, 1, 2]).mean() == pytest.approx(.002, rel=.12)
    assert np.sqrt(variance[2, 7, 6]).mean() == pytest.approx(.009, rel=.12)
    assert (counts[2, 7, 6] >= 128).all()


def test_remote_shadow_cleanup_does_not_reduce_bright_region_correction():
    light, ab = scene()
    other = ab.copy()
    other[:, :200] = (.03, .02)
    a, _ = denoise_regional(ab, light, 3., 3., cell=64)
    b, _ = denoise_regional(other, light, 3., 3., cell=64)
    np.testing.assert_array_equal(a[:, 400:], b[:, 400:])


def test_reduces_noisy_flat_patch_without_luminance_or_mean_colour_change():
    light, ab = scene()
    before_l, before_ab = light.copy(), ab.copy()
    result, audit = denoise_regional(ab, light, 3., 3., cell=64)
    for region in (slice(32, 190), slice(320, 480)):
        delta = result[32:-32, region] - np.array([.03, .02])
        old = ab[32:-32, region] - np.array([.03, .02])
        assert np.square(delta).mean() < .25 * np.square(old).mean()
        np.testing.assert_allclose(result[32:-32, region].mean((0, 1)),
                                   ab[32:-32, region].mean((0, 1)), atol=.00008)
    np.testing.assert_array_equal(ab, before_ab)
    np.testing.assert_array_equal(light, before_l)
    assert audit['quality_approved'] is False


@pytest.mark.parametrize('period', [2, 4, 8, 16])
def test_clean_fine_stripes_are_not_mistaken_for_noise(period):
    x = np.arange(256)[None, :]
    light = np.full((256, 256), .55, np.float32)
    ab = np.empty((256, 256, 2), np.float32)
    ab[..., 0] = .03 + .025 * np.sin(2 * np.pi * x / period)
    ab[..., 1] = .01
    result, _ = denoise_regional(ab, light, 3., 3., cell=64)
    assert np.max(np.abs(result[32:-32, 32:-32] - ab[32:-32, 32:-32])) < 2e-5


def test_clean_equal_lightness_colour_step_remains_exact():
    light = np.full((128, 256), .6, np.float32)
    ab = np.full((128, 256, 2), (.08, -.03), np.float32)
    ab[:, 128:] = (-.04, .07)
    result, _ = denoise_regional(ab, light, 4., 3., cell=64)
    np.testing.assert_array_equal(result, ab)


@pytest.mark.parametrize('direction', [1, -1])
def test_clean_diagonal_stripes_remain_unchanged(direction):
    y, x = np.mgrid[:256, :256]
    light = np.full((256, 256), .55, np.float32)
    ab = np.zeros((256, 256, 2), np.float32)
    ab[..., 0] = .03 + .025 * np.sin(2 * np.pi * (x + direction * y) / 8)
    result, _ = denoise_regional(ab, light, 3., 3., cell=64)
    np.testing.assert_array_equal(result, ab)


def test_noisy_fine_stripes_keep_colour_contrast():
    _, x = np.mgrid[:256, :256]
    light = np.full((256, 256), .55, np.float32)
    clean = np.zeros((256, 256, 2), np.float32)
    wave = np.sin(2 * np.pi * x / 8)
    clean[..., 0] = .03 + .025 * wave
    ab = clean + np.random.default_rng(52).normal(0, .002, clean.shape).astype(np.float32)
    result, _ = denoise_regional(ab, light, 3., 3., cell=64)
    inner = (slice(32, -32), slice(32, -32))
    amplitude = ((result[..., 0][inner] - .03) * wave[inner]).mean() * 2
    assert amplitude > .025 * .98


def test_noisy_equal_lightness_colour_edge_does_not_bleed():
    light = np.full((256, 512), .55, np.float32)
    clean = np.full((256, 512, 2), (.08, -.03), np.float32)
    clean[:, 256:] = (-.04, .07)
    ab = clean + np.random.default_rng(44).normal(0, .003, clean.shape).astype(np.float32)
    result, _ = denoise_regional(ab, light, 4., 3., cell=64)
    np.testing.assert_allclose(result[32:-32, 254:258].mean(0), clean[32:-32, 254:258].mean(0), atol=.0008)


def test_clean_constant_and_sparse_inputs_noop():
    for shape in ((128, 128), (4, 7)):
        light = np.full(shape, .6, np.float32)
        ab = np.full((*shape, 2), (.03, .02), np.float32)
        result, _ = denoise_regional(ab, light, 4., 3., cell=64)
        np.testing.assert_array_equal(result, ab)


@pytest.mark.parametrize('rows', [1, 37, 256])
def test_strip_size_does_not_create_seams(rows):
    light, ab = scene()
    a, _ = denoise_regional(ab, light, 3., 3., cell=64, strip_rows=512)
    b, _ = denoise_regional(ab, light, 3., 3., cell=64, strip_rows=rows)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('radius,threshold', [(.1, 3.), (3., 0.)])
def test_disabled_noop(radius, threshold):
    light, ab = scene()
    result, audit = denoise_regional(ab, light, radius, threshold)
    np.testing.assert_array_equal(result, ab)
    assert audit['disabled']


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1., True])
def test_invalid_parameters_rejected_without_mutation(bad):
    light, ab = scene()
    before = ab.copy()
    with pytest.raises(ValueError):
        denoise_regional(ab, light, 3., bad)
    np.testing.assert_array_equal(ab, before)


def test_nonfinite_input_rejected():
    light, ab = scene()
    ab[1, 2, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        denoise_regional(ab, light, 3., 3.)


def test_sparse_noisy_input_is_not_filled_from_global_estimate():
    light = np.full((8, 9), .5, np.float32)
    ab = np.random.default_rng(19).normal(0, .01, (8, 9, 2)).astype(np.float32)
    result, audit = denoise_regional(ab, light, 3., 3., cell=32)
    np.testing.assert_array_equal(result, ab)
    assert not np.asarray(audit['noise_sigma_grid']).any()


@pytest.mark.parametrize('kwargs', [{'cell': 0}, {'cell': True}, {'strip_rows': 0},
                                  {'strip_rows': 1.5}])
def test_invalid_grid_parameters(kwargs):
    light, ab = scene()
    with pytest.raises(ValueError):
        denoise_regional(ab, light, 3., 3., **kwargs)


@pytest.mark.parametrize('correlation_sigma', [.8, 1.5])
def test_spatially_correlated_colour_noise_is_not_underestimated(correlation_sigma):
    import cv2
    light = np.full((256, 256), .55, np.float32)
    clean = np.full((256, 256, 2), (.03, .02), np.float32)
    noise = np.random.default_rng(70).normal(size=clean.shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), correlation_sigma)
    noise *= .01 / noise.std()
    result, _ = denoise_regional(clean + noise, light, 5., 3., cell=64)
    inner = (slice(32, -32), slice(32, -32))
    assert np.square((result - clean)[inner]).mean() < .35 * np.square(noise[inner]).mean()


@pytest.mark.parametrize('period', [7, 12])
def test_clean_two_dimensional_weave_is_preserved(period):
    y, x = np.mgrid[:256, :256]
    light = np.full((256, 256), .55, np.float32)
    ab = np.full((256, 256, 2), (.03, .02), np.float32)
    ab[..., 0] += .025 * np.sin(2 * np.pi * x / period) * np.sin(2 * np.pi * y / period)
    result, _ = denoise_regional(ab, light, 5., 3., cell=64)
    inner = (slice(32, -32), slice(32, -32))
    assert np.max(np.abs((result - ab)[inner])) < 2e-5
