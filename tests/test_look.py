"""Finishing look: protections (neutral, white, skin, clouds, highlights) and determinism."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rawglow import look
from rawglow.colab_jobs import canonical_bytes


def before_linear_cache_look():
    """Load the unchanged main algorithm, separately from the current helpers."""
    path = Path(__file__).parent / "fixtures/look_before_linear_cache_v1.txt"
    source = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == (
        "cfd5dae59ebdb2c052afc971e02eb16362a4d8d49f961e7a57b1405fde32428b")
    namespace = {"__name__": "rawglow._before_linear_cache",
                 "__package__": "rawglow"}
    # The historical source is SHA-bound; output is compared in this environment.
    exec(compile(source, str(path), "exec"), namespace)  # noqa: S102
    return SimpleNamespace(**namespace)


def _lab(rgb16):
    linear = look.srgb_decode(rgb16.astype(np.float32) / 65535)
    return look._to_lab(linear)


def _patch(rgb8, size=24):
    return np.tile(np.array(rgb8, np.uint16) * 257, (size, size, 1))


def test_validation_requires_complete_finite_parameters():
    assert look.validate_look(look.LOOK_V1) == look.LOOK_V1
    for preset in look.LOOK_PRESETS.values():
        look.validate_look(preset)
    with pytest.raises(ValueError, match="complete"):
        look.validate_look({k: v for k, v in look.LOOK_V1.items() if k != "sky"})
    for key, bad in [("vibrance", True), ("vibrance", float("nan")), ("vibrance", 3.0),
                     ("max_gain", 0.5), ("shoulder", 1.0), ("lift_protect", [0.5, 0.2]),
                     ("version", 2), ("clarity_sigma", 0.0)]:
        with pytest.raises(ValueError):
            look.validate_look({**look.LOOK_V1, key: bad})


def test_neutral_greys_and_white_stay_neutral():
    ramp = np.linspace(0, 65535, 64).astype(np.uint16)
    grey = np.repeat(np.repeat(ramp[None, :, None], 32, 0), 3, 2)
    out, audit = look.apply_look(grey, look.LOOK_V1)
    assert out.dtype == np.uint16 and out.shape == grey.shape
    assert np.abs(out.astype(int) - out[..., :1].astype(int)).max() <= 2  # R=G=B within 2/65535
    assert out[:, -1].min() >= 65530  # white is not pulled down or tinted
    assert audit["exposure_gain"] == 1.0 and audit["quality_approved"] is False


def test_skin_gets_less_boost_than_other_moderate_colours():
    skin, foliage = _patch((205, 150, 125)), _patch((110, 150, 90))
    out_skin, _ = look.apply_look(skin, look.LOOK_V1)
    out_leaf, _ = look.apply_look(foliage, look.LOOK_V1)

    def gain(before, after):
        b, a = _lab(before)[12, 12], _lab(after)[12, 12]
        return np.hypot(a[1], a[2]) / np.hypot(b[1], b[2])
    assert gain(skin, out_skin) < gain(foliage, out_leaf)
    assert gain(foliage, out_leaf) > 1.15


def _chroma_gain(rgb8):
    patch = _patch(rgb8)
    out, _ = look.apply_look(patch, look.LOOK_V1)
    b, a = _lab(patch)[12, 12], _lab(out)[12, 12]
    return np.hypot(a[1], a[2]) / np.hypot(b[1], b[2]), np.degrees(np.arctan2(b[2], b[1])) % 360


def test_reddish_skin_and_lips_get_no_vibrance_but_vivid_orange_does():
    # A reddish complexion (OKLab hue ~45 deg, the backlit face that turned red) and lips
    # sit in the skin core: no saturation is added. A vivid orange object is above the
    # skin chroma ceiling and keeps its boost.
    for skin in ((200, 140, 120), (190, 120, 110)):
        ratio, hue = _chroma_gain(skin)
        assert 25 < hue < 70 and ratio < 1.04
    ratio, _ = _chroma_gain((220, 100, 30))
    assert ratio > 1.05
    with pytest.raises(ValueError, match="skin_core"):
        look.validate_look({**look.LOOK_V1, "skin_core": 50.0})


def test_pale_blue_sky_deepens_but_white_cloud_does_not_turn_blue():
    sky, cloud = _patch((150, 190, 235)), _patch((236, 238, 240))
    out_sky, _ = look.apply_look(sky, look.LOOK_V1)
    out_cloud, _ = look.apply_look(cloud, look.LOOK_V1)
    b, a = _lab(sky)[12, 12], _lab(out_sky)[12, 12]
    assert np.hypot(a[1], a[2]) > 1.3 * np.hypot(b[1], b[2]) and a[0] < b[0]
    cb, ca = _lab(cloud)[12, 12], _lab(out_cloud)[12, 12]
    assert abs(np.hypot(ca[1], ca[2]) - np.hypot(cb[1], cb[2])) < 0.003


def test_exposure_lifts_shadows_not_highlights_and_is_capped():
    image = np.zeros((96, 96, 3), np.uint16)
    image[:, :48] = 9000   # dark half
    image[:, 48:] = 60000  # bright half (sky-like)
    exposure_only = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0}
    out, audit = look.apply_look(image, exposure_only, reference_median=0.95)
    assert audit["exposure_gain"] == look.LOOK_V1["max_gain"]
    assert out[48, 10, 0] > image[48, 10, 0] * 1.3
    assert abs(int(out[48, 90, 0]) - 60000) < 1500
    none, audit_none = look.apply_look(image, exposure_only)
    assert audit_none["exposure_gain"] == 1.0 and out[48, 10, 0] > none[48, 10, 0]
    with pytest.raises(ValueError):
        look.apply_look(image, look.LOOK_V1, reference_median=1.5)


def test_result_is_deterministic_and_independent_of_strip_size(monkeypatch):
    rng = np.random.default_rng(7)
    image = (rng.random((70, 53, 3)) * 65535).astype(np.uint16)
    first, audit = look.apply_look(image, look.LOOK_V1, reference_median=0.3)
    again, _ = look.apply_look(image, look.LOOK_V1, reference_median=0.3)
    monkeypatch.setattr(look, "STRIP", 9)
    stripped, audit_strip = look.apply_look(image, look.LOOK_V1, reference_median=0.3)
    assert np.array_equal(first, again) and np.array_equal(first, stripped)
    assert audit == audit_strip


@pytest.mark.parametrize("bad_rounds", [0, 2, 7, 8])
def test_gamut_output_uses_the_final_lab_conversion(monkeypatch, bad_rounds):
    # A deterministic inverse transform crosses the gamut boundary after a
    # known number of chroma reductions. Its green/blue output depends on the
    # current chroma, so reusing a stale conversion after exhaustion is visible.
    converted = []
    threshold = None

    def inverse(lab):
        nonlocal threshold
        if threshold is None:
            initial = float(lab[0, 0, 1])
            assert initial > 0
            threshold = initial * (0.85 ** (bad_rounds - .5) if bad_rounds else 2)
        converted.append(lab.copy())
        linear = np.empty_like(lab)
        linear[..., 0] = np.where(lab[..., 1] > threshold, -.1, .25)
        linear[..., 1:] = lab[..., 1:] + np.float32(.5)
        return linear

    monkeypatch.setattr(look, "_to_linear", inverse)
    output, audit = look.apply_look(_patch((230, 20, 50), 12), look.LOOK_V1)
    assert len(converted) == bad_rounds + 1
    final_lab = converted[0].copy()
    for _ in range(bad_rounds):
        final_lab[..., 1:] *= np.float32(.85)
    assert np.array_equal(converted[-1], final_lab)
    expected_linear = np.empty_like(final_lab)
    expected_linear[..., 0] = .25
    expected_linear[..., 1:] = final_lab[..., 1:] + np.float32(.5)
    expected = np.rint(look.srgb_encode(expected_linear) * 65535).astype(np.uint16)
    assert np.array_equal(output, expected)
    assert audit["gamut_mapped_fraction"] == (1.0 if bad_rounds else 0.0)
    assert audit["quality_approved"] is False


@pytest.mark.parametrize("preset", ["natural", "vivid", "rich"])
@pytest.mark.parametrize("person", [False, True])
def test_linear_cache_preserves_the_frozen_look_pixels_and_audit(preset, person):
    old = before_linear_cache_look()
    rng = np.random.default_rng(651)
    image = rng.integers(0, 65536, (280, 31, 3), dtype=np.uint16)
    image[12:80, 8:18] = (4500, 3000, 2700)
    original = image.tobytes()
    alpha = None
    found = []
    if person:
        alpha = np.zeros((70, 31), np.float32)
        alpha[:, 6:24] = 1
        found = [{"x": 8., "y": 12., "w": 10., "h": 40.}]
    kwargs = {"reference_median": .3, "faces": found, "matte": alpha}
    expected, old_audit = old.apply_look(image, old.LOOK_PRESETS[preset], **kwargs)
    actual, new_audit = look.apply_look(image, look.LOOK_PRESETS[preset], **kwargs)
    assert actual.tobytes() == expected.tobytes()
    assert canonical_bytes(new_audit) == canonical_bytes(old_audit)
    assert image.tobytes() == original
    assert new_audit["matte_used"] is person


def test_float_input_matches_uint16_and_bad_inputs_are_refused():
    image = _patch((120, 160, 200), 16)
    as_float = image.astype(np.float64) / 65535
    assert np.array_equal(look.apply_look(image, look.LOOK_V1)[0],
                          look.apply_look(as_float, look.LOOK_V1)[0])
    for bad in (image[..., :2], image.astype(np.int32), np.full((16, 16, 3), np.nan)):
        with pytest.raises(ValueError):
            look.apply_look(bad, look.LOOK_V1)


def test_reference_median_from_camera_jpeg():
    grey = np.full((16, 16, 3), 119, np.uint8)  # ~18% linear
    assert abs(look.reference_median_luminance(grey) - 0.184) < 0.005
    with pytest.raises(ValueError):
        look.reference_median_luminance(grey.astype(np.uint16))


def test_backlit_shadow_lift_without_halo_on_the_bright_side():
    image = np.full((120, 120, 3), 62000, np.uint16)  # bright sky
    image[40:80, 40:80] = 4000                           # dark backlit subject
    params = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0}
    out, audit = look.apply_look(image, params)        # no reference: gain 1, shadow lift only
    assert audit["exposure_gain"] == 1.0
    subject_in, subject_out = image[60, 60, 0], out[60, 60, 0]
    assert subject_out > subject_in * 1.25
    # sky right next to the subject is not lifted (no bright halo)
    assert abs(int(out[60, 82, 0]) - int(image[60, 82, 0])) <= 400
    assert abs(int(out[60, 110, 0]) - int(image[60, 110, 0])) <= 400


def test_zero_shadow_lift_and_no_reference_is_tone_identity_for_greys():
    ramp = np.linspace(2000, 63000, 40).astype(np.uint16)
    grey = np.repeat(np.repeat(ramp[None, :, None], 16, 0), 3, 2)
    flat = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "shadow_lift_ev": 0.0,
            "cloud_clarity": 0.0}
    out, _ = look.apply_look(grey, flat)
    assert np.abs(out.astype(int) - grey.astype(int)).max() <= 3


def test_dark_face_gets_soft_fill_light_inside_its_ellipse_only():
    image = np.full((200, 200, 3), 60000, np.uint16)   # bright background (sky/window)
    image[60:200, 70:130] = 9000                         # dark backlit person
    image[0:8, 0:8] = 9000                               # unrelated dark patch far away
    face = {"x": 80.0, "y": 60.0, "w": 40.0, "h": 50.0}
    params = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0,
              "shadow_lift_ev": 0.0}
    plain, _ = look.apply_look(image, params)
    lifted, audit = look.apply_look(image, params, faces=[face])
    assert audit["faces"][0]["ev"] > 0.5
    assert lifted[85, 100, 0] > plain[85, 100, 0] * 1.3            # face centre brighter
    assert lifted[195, 100, 0] > plain[195, 100, 0]                 # body: fill light too
    assert lifted[4, 4, 0] == plain[4, 4, 0]                        # outside the ellipse
    assert abs(int(lifted[85, 140, 0]) - int(plain[85, 140, 0])) <= 300  # bright side: no halo
    bright_face = {"x": 10.0, "y": 10.0, "w": 40.0, "h": 40.0}     # already bright: no lift
    again, audit2 = look.apply_look(image, params, faces=[bright_face])
    assert audit2["faces"][0]["ev"] == 0.0 and np.array_equal(again, plain)
    with pytest.raises(ValueError):
        look.apply_look(image, params, faces=[{"x": 1.0, "y": 1.0, "w": 2.0, "h": float("nan")}])


def test_yellow_statue_face_is_not_lifted_but_a_dark_skin_face_is():
    params = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0,
              "shadow_lift_ev": 0.0}
    face = {"x": 80.0, "y": 60.0, "w": 40.0, "h": 50.0}
    for colour, lifted in (((11000, 9500, 1500), False), ((11000, 8000, 6500), True)):
        image = np.full((200, 200, 3), 60000, np.uint16)
        image[60:200, 70:130] = colour
        plain, _ = look.apply_look(image, params)
        out, audit = look.apply_look(image, params, faces=[face])
        record = audit["faces"][0]
        if lifted:
            assert record["ev"] > 0.5 and "skipped" not in record
            assert out[85, 100, 0] > plain[85, 100, 0] * 1.3
        else:
            assert record["skipped"] == "non_skin_hue" and record["ev"] == 0.0
            assert record["core_hue_deg"] > look.FACE_SKIN_HUE[1]
            assert np.array_equal(out, plain)


def test_red_lit_face_is_lifted_but_a_green_face_is_not():
    # Stage light or red food pushes real skin to about -10 deg; a green railing
    # detected as a face stays outside the skin window.
    params = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0,
              "shadow_lift_ev": 0.0}
    face = {"x": 80.0, "y": 60.0, "w": 40.0, "h": 50.0}
    for colour, lifted in (((11000, 5500, 8000), True), ((6000, 11000, 7000), False)):
        image = np.full((200, 200, 3), 60000, np.uint16)
        image[60:200, 70:130] = colour
        _, audit = look.apply_look(image, params, faces=[face])
        record = audit["faces"][0]
        if lifted:
            assert record["ev"] > 0.5 and "skipped" not in record
        else:
            assert record["skipped"] == "non_skin_hue" and record["ev"] == 0.0


def test_matte_keeps_fill_light_off_the_background():
    image = np.full((200, 200, 3), 9000, np.uint16)       # dark person AND dark background
    face = {"x": 80.0, "y": 40.0, "w": 40.0, "h": 50.0}
    matte = np.zeros((50, 50), np.float32)
    matte[10:50, 20:30] = 1.0                              # person = central column (x 80..120)
    params = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0,
              "shadow_lift_ev": 0.0}
    no_matte, _ = look.apply_look(image, params, faces=[face])
    with_matte, audit = look.apply_look(image, params, faces=[face], matte=matte)
    plain, _ = look.apply_look(image, params)
    assert audit["matte_used"] is True
    assert with_matte[100, 100, 0] > plain[100, 100, 0] * 1.3        # person lifted
    assert no_matte[100, 60, 0] > plain[100, 60, 0] * 1.2            # ellipse alone spills
    assert abs(int(with_matte[100, 60, 0]) - int(plain[100, 60, 0])) <= 60  # matte stops it
    with pytest.raises(ValueError):
        look.apply_look(image, params, faces=[face], matte=matte * 2)


_DENOISE_ONLY = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0,
                 "shadow_lift_ev": 0.0, "vibrance": 0.0, "sky": 0.0,
                 "chroma_denoise_sigma": 0.02}


@pytest.mark.parametrize("size", [200, 800])
def test_fill_feather_never_expands_into_zero_alpha_background(size):
    image = np.full((size, size, 3), 9000, np.uint16)
    matte = np.zeros((size, size), np.float32)
    matte[:, 2 * size // 5:3 * size // 5] = 1
    original = matte.copy()
    face = {"x": .4 * size, "y": .2 * size, "w": .2 * size, "h": .25 * size}
    params = {**_DENOISE_ONLY, "chroma_denoise_threshold": 0.0}
    baseline, _ = look.apply_look(image, params)
    out, audit = look.apply_look(image, params, faces=[face], matte=matte)
    # Check every background pixel, including the first pixel outside the matte.
    assert np.array_equal(out[matte == 0], baseline[matte == 0])
    assert out[size // 2, size // 2, 0] > baseline[size // 2, size // 2, 0] * 1.3
    assert np.array_equal(matte, original) and np.all(image == 9000)
    assert audit["matte_support_policy"] == "bounded-resized-matte-v1"


def test_soft_matte_support_is_continuous_and_not_increased_by_feather(monkeypatch):
    image = np.full((200, 200, 3), 9000, np.uint16)
    matte = np.zeros((200, 200), np.float32)
    matte[:, 70:130] = np.linspace(0, 1, 60, dtype=np.float32)
    face = {"x": 80., "y": 40., "w": 40., "h": 50.}
    params = {**_DENOISE_ONLY, "chroma_denoise_threshold": 0.0}
    softened, _ = look.apply_look(image, params, faces=[face], matte=matte)
    # Isolate the envelope: without blur the unmodified alpha is the upper bound.
    monkeypatch.setattr(look, "_gauss", lambda plane, sigma: plane.copy())
    unfeathered, _ = look.apply_look(image, params, faces=[face], matte=matte)
    assert np.all(softened.astype(int) <= unfeathered.astype(int) + 1)
    assert softened[100, 75, 0] > 9000  # small positive alpha is not thresholded away
    assert np.array_equal(softened[matte == 0], image[matte == 0])


def test_chroma_noise_is_reduced_before_any_boost_and_lightness_kept():
    rng = np.random.default_rng(11)
    image = np.tile(np.array([120, 150, 190], np.float32), (200, 200, 1))
    image += rng.normal(0, 6, (200, 200, 3)).astype(np.float32)  # per-channel = colour noise
    image = np.clip(image * 257, 0, 65535).astype(np.uint16)
    out, audit = look.apply_look(image, _DENOISE_ONLY)
    before, after = _lab(image), _lab(out)
    assert after[..., 1:].std(axis=(0, 1)).max() < 0.5 * before[..., 1:].std(axis=(0, 1)).min()
    assert abs(float(after[..., 0].mean() - before[..., 0].mean())) < 0.002
    assert np.abs(after[..., 0] - before[..., 0]).max() < 0.01  # lightness is not smoothed
    assert audit["chroma_denoise_mean_change"] > 0


def test_noise_free_image_and_its_colour_edges_are_left_alone():
    image = np.zeros((120, 120, 3), np.uint16)
    image[:, :60] = np.array([60, 110, 200]) * 257   # blue
    image[:, 60:] = np.array([200, 80, 70]) * 257    # red, similar lightness
    out, _ = look.apply_look(image, _DENOISE_ONLY)
    before, after = _lab(image), _lab(out)
    change = np.abs(after[..., 1:] - before[..., 1:])
    assert change.max() < 2e-3  # no noise measured -> nothing changes, edge included
    assert np.hypot(*after[60, 58, 1:]) > 0.1 and np.hypot(*after[60, 61, 1:]) > 0.1


def test_noisy_colour_edge_keeps_its_boundary():
    rng = np.random.default_rng(5)
    image = np.zeros((160, 160, 3), np.float32)
    image[:, :80] = [60, 110, 200]
    image[:, 80:] = [200, 80, 70]
    image += rng.normal(0, 5, image.shape).astype(np.float32)
    image = np.clip(image * 257, 0, 65535).astype(np.uint16)
    out, _ = look.apply_look(image, _DENOISE_ONLY)
    after = _lab(out)
    left, right = after[:, 70:78, 1:].mean(axis=(0, 1)), after[:, 82:90, 1:].mean(axis=(0, 1))
    before = _lab(image)
    assert np.hypot(*(left - before[:, 70:78, 1:].mean(axis=(0, 1)))) < 0.01   # no bleed
    assert np.hypot(*(right - before[:, 82:90, 1:].mean(axis=(0, 1)))) < 0.01
    flat_before = before[:, 10:60, 1:].std(axis=(0, 1)).max()
    assert after[:, 10:60, 1:].std(axis=(0, 1)).max() < 0.6 * flat_before   # noise still reduced


def test_local_face_reference_matches_full_vivid_at_edges_and_overlaps():
    from rawglow.look import LOOK_PRESETS, apply_look
    from rawglow.people_colour import finish_face_colour

    rgb = np.random.default_rng(927).integers(0, 65536, (175, 191, 3), dtype=np.uint16)
    faces = [dict(x=0, y=13, w=70, h=100), dict(x=40, y=40, w=70, h=100)]
    args = dict(faces=faces, reference_median=0.4)
    expected, _ = apply_look(rgb, LOOK_PRESETS["rich"], protect_people=True, **args)
    # The reference shares the protected look's exposure (gain 2 here).
    vivid, _ = apply_look(rgb, LOOK_PRESETS["vivid"], keep_midtones=True, **args)
    finish_face_colour(expected, vivid, faces)
    actual, _ = apply_look(rgb, LOOK_PRESETS["rich"], protect_people=True,
                           face_reference=True, **args)
    np.testing.assert_array_equal(actual, expected)


def _camera_core(hue_deg, chroma, calls):
    def camera_lab(y0, y1, x0, x1):
        calls.append((y0, y1, x0, x1))
        angle = math.radians(hue_deg)
        return np.tile(np.float32([0.6, chroma * math.cos(angle), chroma * math.sin(angle)]),
                       ((y1 - y0) * (x1 - x0), 1))
    return camera_lab


def _unavailable(reason, calls):
    def camera_lab(y0, y1, x0, x1):
        calls.append((y0, y1, x0, x1))
        raise look.FaceCameraUnavailable(reason)
    return camera_lab


FACE_PARAMS = {**look.LOOK_V1, "contrast": 0.0, "clarity": 0.0, "cloud_clarity": 0.0, "shadow_lift_ev": 0.0}
FACE_BOX = {"x": 80.0, "y": 60.0, "w": 40.0, "h": 50.0}
YELLOW_CORE, SKIN_CORE = (11000, 9500, 1500), (11000, 8000, 6500)


def _face_image(colour):
    image = np.full((200, 200, 3), 60000, np.uint16)
    image[60:200, 70:130] = colour
    return image


@pytest.mark.parametrize("name, core, camera, lifted, checked", [
    # Yellow statue: the developed core and the camera core are both clearly non-skin.
    ("statue", YELLOW_CORE, (90.8, 0.0657), False, True),
    # Real face under green foliage light: the developed core looks non-skin, the camera core is dull.
    ("green cast", YELLOW_CORE, (108.0, 0.0341), True, True),
    # Top-down head over a blue dress: non-skin hue in the camera too, but far below the chroma floor.
    ("blue dress", YELLOW_CORE, (270.6, 0.0215), True, True),
    # Developed core is skin: the camera is never consulted, even at the edge or beyond it.
    ("edge camera", SKIN_CORE, (80.1, 0.0491), True, False),
    ("vivid camera", SKIN_CORE, (95.0, 0.09), True, False),
])
def test_camera_jpeg_confirms_non_skin_face_skip(name, core, camera, lifted, checked):
    image = _face_image(core)
    calls = []
    plain, _ = look.apply_look(image, FACE_PARAMS)
    out, audit = look.apply_look(image, FACE_PARAMS, faces=[FACE_BOX], face_camera=_camera_core(*camera, calls))
    record = audit["faces"][0]
    assert bool(calls) == checked, name
    if checked:
        assert record["camera_check"] == {"hue_deg": camera[0], "chroma": camera[1], "skip": not lifted}
        assert record["core_hue_deg"] > look.FACE_SKIN_HUE[1]
    else:
        assert "camera_check" not in record
    if lifted:
        assert record["ev"] > 0.5 and "skipped" not in record
        assert out[85, 100, 0] > plain[85, 100, 0] * 1.3
    else:
        assert record["skipped"] == "non_skin_hue" and record["ev"] == 0.0
        assert np.array_equal(out, plain)


def test_unavailable_camera_keeps_the_developed_core_decision():
    calls = []
    for core, skipped in ((YELLOW_CORE, True), (SKIN_CORE, False)):
        _, audit = look.apply_look(_face_image(core), FACE_PARAMS, faces=[FACE_BOX],
                                   face_camera=_unavailable("camera JPEG landmarks do not agree", calls))
        record = audit["faces"][0]
        assert (record.get("skipped") == "non_skin_hue") == skipped
        assert ("camera_check" in record) == skipped
        if skipped:
            assert record["camera_check"] == {"fallback": "camera JPEG landmarks do not agree"}
    assert len(calls) == 1


def test_red_lit_face_is_lifted_but_a_green_face_is_not():
    # Stage light or red food pushes real skin to about -10 deg; a green railing
    # detected as a face stays outside the skin window.
    for colour, lifted in (((11000, 5500, 8000), True), ((6000, 11000, 7000), False)):
        _, audit = look.apply_look(_face_image(colour), FACE_PARAMS, faces=[FACE_BOX])
        record = audit["faces"][0]
        if lifted:
            assert record["ev"] > 0.5 and "skipped" not in record
        else:
            assert record["skipped"] == "non_skin_hue" and record["ev"] == 0.0


def test_no_candidate_face_never_reads_the_camera():
    calls = []
    camera = _camera_core(90.8, 0.0657, calls)
    image = _face_image(YELLOW_CORE)
    without, _ = look.apply_look(image, FACE_PARAMS)
    out, audit = look.apply_look(image, FACE_PARAMS, faces=[], face_camera=camera)
    assert np.array_equal(out, without) and audit["faces"] == []
    bright = np.full((200, 200, 3), 60000, np.uint16)
    _, audit = look.apply_look(bright, FACE_PARAMS, faces=[FACE_BOX], face_camera=camera)
    assert audit["faces"][0]["ev"] == 0.0 and "camera_check" not in audit["faces"][0]
    assert calls == []


def test_camera_core_sampler_reads_and_aligns_once_and_only_when_asked(monkeypatch):
    from rawglow import clothing_colour

    camera = np.zeros((100, 150, 3), np.uint8)
    camera[:, :75] = (40, 160, 60)
    camera[:, 75:] = (230, 200, 20)
    master = np.zeros((200, 300, 3), np.uint16)
    reads, aligned = [], []

    def read():
        reads.append(1)
        return camera

    def align(jpeg, frame):
        aligned.append(frame is master)
        return np.float64([[2, 0, 0.5], [0, 2, 0.5]]), {"inliers": 50}

    monkeypatch.setattr(clothing_colour, "align_camera", align)
    sample = clothing_colour.camera_core_sampler(read, master)
    assert reads == [] and aligned == []
    right = sample(20, 60, 200, 260)
    left = sample(20, 60, 20, 80)
    assert reads == [1] and aligned == [True]
    np.testing.assert_allclose(right[0, 0], clothing_colour.oklab(np.uint8([[[230, 200, 20]]]), 255)[0, 0], atol=1e-5)
    np.testing.assert_allclose(left[0, 0], clothing_colour.oklab(np.uint8([[[40, 160, 60]]]), 255)[0, 0], atol=1e-5)

    def fail(jpeg, frame):
        aligned.append("fail")
        raise clothing_colour.AlignmentError("too few matching camera JPEG landmarks")

    monkeypatch.setattr(clothing_colour, "align_camera", fail)
    broken = clothing_colour.camera_core_sampler(read, master)
    for _ in range(2):
        with pytest.raises(look.FaceCameraUnavailable, match="too few matching"):
            broken(0, 10, 0, 10)
    assert aligned.count("fail") == 1
