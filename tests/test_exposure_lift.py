"""A large exposure gain must not press a stop of midtones into one brightness."""

import math

import numpy as np
import pytest

from rawglow import look

LO, HI = look.LOOK_V1["lift_protect"]
LIMIT = math.exp((1 - look.LIFT_MIN_SLOPE) / 1.5652)  # 1.376: the plain fade keeps half up to here


def tone_slope(gain, min_slope, samples=20001):
    """(input luminance, d log output / d log input) of the exposure lift alone."""
    source = np.geomspace(0.002, 1, samples).astype(np.float64)
    weight = look._lift_weight(LO, HI, (source * gain).astype(np.float32), gain, min_slope)
    lifted = np.log(source) + (1 - weight.astype(np.float64)) * math.log(gain)
    return source[1:], np.diff(lifted) / np.diff(np.log(source))


def test_the_plain_fade_flattens_and_then_reverses_midtones():
    assert tone_slope(1.9, None)[1].min() < 0.02
    assert tone_slope(2.0, None)[1].min() < -0.05


@pytest.mark.parametrize("gain", [1.38, 1.5, 1.7, 1.9, 2.0, 3.0, 4.0])
def test_midtones_keep_half_of_their_contrast_at_any_gain(gain):
    source, slope = tone_slope(gain, look.LIFT_MIN_SLOPE)
    assert slope.min() > look.LIFT_MIN_SLOPE - 0.01
    assert slope.max() < 1.01
    # No corner: the slope leaves 1 and returns to it gradually, so a smooth surface shows no
    # line. Steps of 0.3 percent in luminance; a corner would jump by 0.25 or more in one step.
    assert np.abs(np.diff(tone_slope(gain, look.LIFT_MIN_SLOPE, 2001)[1])).max() < 0.03
    # Bright regions still keep their own brightness.
    assert (slope[source > 0.95] > 0.99).all()


@pytest.mark.parametrize("gain", [1.0, 1.2, 1.3, 1.37])
def test_gains_the_cap_does_not_reach_keep_every_pixel(gain):
    assert gain < LIMIT
    x = np.linspace(0, gain, 50001, dtype=np.float32)
    np.testing.assert_array_equal(look._lift_weight(LO, HI, x, gain, look.LIFT_MIN_SLOPE),
                                  look._smooth(LO, HI, x))
    assert look._lift_fade(LO, HI, gain, look.LIFT_MIN_SLOPE) is None


def test_the_change_grows_from_nothing_as_the_gain_passes_the_limit():
    x = np.linspace(0, 2, 50001, dtype=np.float32)
    plain = look._smooth(LO, HI, x)
    change = [float((plain - look._lift_weight(LO, HI, x, gain, look.LIFT_MIN_SLOPE)).max())
              for gain in (LIMIT + 0.0003, 1.4, 1.5, 1.7, 2.0)]
    assert 0 < change[0] < 0.01 and change == sorted(change) and change[-1] > 0.3


def test_the_switch_can_be_set_apart_from_people_protection():
    image, _ = grey_ramp()
    kwargs = {"reference_median": 0.5}
    plain, plain_audit = look.apply_look(image, look.LOOK_V1, **kwargs)
    kept, audit = look.apply_look(image, look.LOOK_V1, keep_midtones=True, **kwargs)
    protected, _ = look.apply_look(image, look.LOOK_V1, protect_people=True, **kwargs)
    off, off_audit = look.apply_look(image, look.LOOK_V1, protect_people=True, keep_midtones=False, **kwargs)
    assert "exposure_lift" not in plain_audit and "exposure_lift" not in off_audit
    assert audit["exposure_lift"]["policy"] == look.LIFT_POLICY
    assert not np.array_equal(kept, plain) and not np.array_equal(off, protected)
    with pytest.raises(TypeError, match="keep_midtones"):
        look.apply_look(image, look.LOOK_V1, keep_midtones=1)


@pytest.mark.parametrize("gain", [1.5, 2.0, 4.0])
def test_nothing_gets_darker_and_dark_tones_keep_their_lift(gain):
    x = np.linspace(0, gain, 50001, dtype=np.float32)
    plain = look._smooth(LO, HI, x)
    slowed = look._lift_weight(LO, HI, x, gain, look.LIFT_MIN_SLOPE)
    x_a, _, _, x_p, x_b, stretch, end = look._lift_fade(LO, HI, gain, look.LIFT_MIN_SLOPE)
    assert (slowed <= plain + 1e-6).all() and slowed.min() >= 0 and slowed.max() <= 1
    np.testing.assert_array_equal(slowed[x <= x_a], plain[x <= x_a])
    assert LO < x_a < x_p < end < gain and x_a < x_b < HI and stretch > 1
    assert (slowed[x >= end * 1.001] == 1).all()


def grey_ramp():
    """Linear luminance 0.02 to 0.6 from left to right, with a dark majority so the gain is 2."""
    row = np.geomspace(0.02, 0.6, 900).astype(np.float32)
    image = np.repeat(np.rint(look.srgb_encode(row) * 65535).astype(np.uint16)[None, :, None], 3, axis=2)
    return np.concatenate([np.repeat(image, 120, axis=0), np.full((400, 900, 3), 4000, np.uint16)]), row


def ramp_output(**protection):
    image, row = grey_ramp()
    exposure_only = {**look.LOOK_PRESETS["rich"], "contrast": 0.0, "clarity": 0.0, "vibrance": 0.0}
    out, audit = look.apply_look(image, exposure_only, reference_median=0.5, **protection)
    assert audit["exposure_gain"] == 2.0
    return row, look.srgb_decode(out[60, :, 1].astype(np.float32) / 65535), audit


def test_rich_look_keeps_midtone_steps_on_a_strongly_lifted_photo():
    row, plain, plain_audit = ramp_output()
    _, slowed, audit = ramp_output(protect_people=True)
    band = (row > 0.14) & (row < 0.26)
    span = math.log(row[band][-1] / row[band][0])
    # Without the cap this band, almost a stop wide, comes out nearly flat.
    assert math.log(plain[band][-1] / plain[band][0]) < 0.15 * span
    assert math.log(slowed[band][-1] / slowed[band][0]) > 0.45 * span
    assert (np.diff(slowed[30:-30].astype(np.float64)) >= 0).all()
    dark, bright = row < 0.1, row > 0.5
    np.testing.assert_allclose(slowed[dark], plain[dark], rtol=2e-3)
    np.testing.assert_allclose(slowed[bright], plain[bright], rtol=2e-3)
    assert (slowed >= plain * (1 - 2e-3)).all()
    assert "exposure_lift" not in plain_audit
    assert audit["exposure_lift"] == {"policy": look.LIFT_POLICY, "min_slope": 0.5,
                                      "fade_end": pytest.approx(1.046, abs=0.002)}


def test_a_mildly_lifted_rich_photo_records_the_plain_fade():
    image, _ = grey_ramp()
    median = float(look.srgb_decode(np.float32(4000 / 65535)))
    _, audit = look.apply_look(image, look.LOOK_PRESETS["rich"], reference_median=1.2 * median,
                               protect_people=True)
    assert 1 < audit["exposure_gain"] < LIMIT
    assert audit["exposure_lift"]["fade_end"] == HI


# The face fill light: the same fault, with a strength that differs from pixel to pixel.

FILL_LO, FILL_HI = look.LOOK_V1["face_protect"]


def filled(stops, x):
    """Log luminance after the slowed fill of ``stops`` at every luminance ``x``, and its weight."""
    fill = np.full(x.shape, stops, np.float32)
    weight, _ = look._fill_weight(FILL_LO, FILL_HI, x, fill, look.LIFT_MIN_SLOPE)
    return np.log(x.astype(np.float64)) + (1 - weight.astype(np.float64)) * stops * math.log(2), weight


@pytest.mark.parametrize("stops, floor", [(0.3, 0.48), (0.5, 0.48), (0.7, 0.48), (0.85, 0.48), (1.0, 0.4), (1.5, 0.1)])
def test_the_fill_light_keeps_contrast_and_never_passes_white(stops, floor):
    x = np.geomspace(0.05, 1.0, 4001).astype(np.float32)
    lifted, weight = filled(stops, x)
    slope = np.diff(lifted) / np.diff(np.log(x.astype(np.float64)))
    assert slope.min() > floor and slope.max() < 1.02
    assert np.abs(np.diff(slope)).max() < 0.05  # no corner that a smooth surface would show as a line
    assert lifted.max() <= 1e-6  # brighter than white would make the shoulder darken the whole photo
    plain = look._smooth(FILL_LO, FILL_HI, x)
    assert (weight <= plain + 1e-5).all()  # nothing gets darker
    np.testing.assert_array_equal(weight[x <= FILL_LO], 0)
    if stops >= 0.6:
        reversed_ = np.diff(np.log(x) + (1 - plain) * stops * math.log(2))
        assert reversed_.min() < -1e-5


def test_the_fill_table_follows_the_exact_fade():
    x = np.geomspace(0.1, 1.3, 5000).astype(np.float32)
    first, last, _ = look._fill_fades(FILL_LO, FILL_HI, look.LIFT_MIN_SLOPE)
    assert first == pytest.approx(0.2660, abs=1e-3) and last == pytest.approx(0.8575, abs=1e-3)
    assert look._lift_fade(FILL_LO, FILL_HI, 2 ** last, look.LIFT_MIN_SLOPE)[6] == pytest.approx(1, abs=1e-6)
    for stops in (0.27, 0.3337, 0.5, 0.71, last):
        exact = look._lift_weight(FILL_LO, FILL_HI, x, 2 ** stops, look.LIFT_MIN_SLOPE)
        np.testing.assert_allclose(filled(stops, x)[1], exact, atol=1e-3)


def test_a_weak_fill_keeps_its_pixels_and_strength_changes_leave_no_edge():
    x = np.geomspace(0.05, 1.2, 3001).astype(np.float32)
    for stops in (0.0, 0.1, 0.2659):
        np.testing.assert_array_equal(filled(stops, x)[1], look._smooth(FILL_LO, FILL_HI, x))
    # The fill eases out across the picture. More fill never gives less light, and a small
    # step in fill gives a small step in light, also where the slower fade begins.
    steps = np.diff(np.stack([filled(stops, x)[0] for stops in np.linspace(0, 1, 401)]), axis=0)
    assert steps.min() > -1e-5 and steps.max() < 0.02


def pale_dress(**options):
    """A dark face above a pale surface whose luminance rises from 0.186 to 0.845 from left to right."""
    row = np.geomspace(0.186, 0.845, 200).astype(np.float32)
    linear = np.full((400, 600), 0.2, np.float32)
    linear[60:120, 270:330] = 0.09
    linear[150:250, 200:400] = row
    image = np.repeat(np.rint(look.srgb_encode(linear) * 65535).astype(np.uint16)[..., None], 3, axis=2)
    params = {**look.LOOK_PRESETS["rich"], "contrast": 0.0, "clarity": 0.0, "vibrance": 0.0, "cloud_clarity": 0.0}
    face = {"x": 270, "y": 60, "w": 60, "h": 60}
    out, audit = look.apply_look(image, params, faces=[face], protect_people=True, **options)
    return row, look.srgb_decode(out[..., 1].astype(np.float32) / 65535), audit


def test_folds_in_pale_clothing_survive_the_fill_light():
    row, plain, plain_audit = pale_dress(keep_midtones=False)
    _, slowed, audit = pale_dress()
    assert audit["faces"][0]["ev"] == 1.0
    centre = slice(80, 120)  # below the face, where the fill is strongest
    before, after = plain[180, 200:400][centre], slowed[180, 200:400][centre]
    assert before[-1] < before[0]  # the plain fade turns light and dark around
    assert (np.diff(after.astype(np.float64)) > 0).all()
    span = math.log(row[centre][-1] / row[centre][0])
    assert math.log(after[-1] / after[0]) > 0.35 * span
    assert (slowed >= plain - 2e-4).all()
    # Away from the fill, and on the dark face itself, nothing changes.
    np.testing.assert_array_equal(slowed[:, :140], plain[:, :140])
    np.testing.assert_array_equal(slowed[70:110, 280:320], plain[70:110, 280:320])
    assert "face_fill" not in plain_audit
    assert audit["face_fill"]["policy"] == look.FILL_POLICY and audit["face_fill"]["slowed_pixels"] > 1000


def test_a_photo_without_faces_records_no_slowed_fill():
    image, _ = grey_ramp()
    _, audit = look.apply_look(image, look.LOOK_PRESETS["rich"], reference_median=0.5, protect_people=True)
    assert audit["face_fill"] == {"policy": look.FILL_POLICY, "min_slope": 0.5, "slowed_pixels": 0}


def test_the_lift_reaches_a_backlit_outline_without_a_dark_band():
    rng = np.random.default_rng(3)
    luminance = np.full((200, 400), .012, np.float32) * np.exp2(rng.normal(0, .1, (200, 400))).astype(np.float32)
    luminance[:, 200:] = .8
    sigma = 12
    old, new = (look._surround(luminance, sigma, look._gauss, keep) for keep in (False, True))
    assert old[100, 185:199].min() > .05  # the sky used to leak this far into the subject
    assert new[:, :198].max() < .035  # still in the full-lift end of shadow_range
    assert (new >= luminance).all() and new[:, 200:].min() >= .8

    texture = np.full((200, 200), .05, np.float32) * np.exp2(rng.normal(0, .6, (200, 200))).astype(np.float32)
    np.testing.assert_array_equal(look._surround(texture, sigma, look._gauss, True),
                                  look._surround(texture, sigma, look._gauss, False))
