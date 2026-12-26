"""Smooth vivid surfaces must stay smooth: no contour lines, no split along a class border."""

import numpy as np
import pytest

from rawglow import background_chroma, look
from rawglow.clothing_colour import oklab
from tests.test_colour_seams import aligned


def vivid_ramp():
    """A smooth blue surface whose rich colours pass the sRGB gamut edge."""
    t = np.linspace(0, 1, 600, dtype=np.float32)
    lab = np.zeros((200, 600, 3), np.float32)
    lab[..., 0] = 0.45 + 0.3 * t
    angle, chroma = np.radians(225.0), 0.085 + 0.05 * t
    lab[..., 1], lab[..., 2] = chroma * np.cos(angle), chroma * np.sin(angle)
    return np.rint(look.srgb_encode(look._to_linear(lab)) * 65535).astype(np.uint16)


def chroma_steps(rgb):
    row = oklab(rgb[100, 20:580], 65535)
    return np.abs(np.diff(np.hypot(row[:, 1], row[:, 2])))


def test_rich_look_draws_no_contours_on_a_vivid_surface():
    rgb = vivid_ramp()
    labels = np.full((200, 600), 41, np.uint8)
    out, audit = look.apply_look(rgb, look.LOOK_PRESETS["rich"], protect_people=True, scene_labels=labels)
    assert audit["gamut_mapped_fraction"] > 0.1
    assert chroma_steps(rgb).max() < 0.001
    assert chroma_steps(out).max() < 0.002


def test_vivid_look_keeps_its_frozen_gamut_steps():
    out, audit = look.apply_look(vivid_ramp(), {**look.LOOK_V1, "vibrance": 0.85})
    assert audit["gamut_mapped_fraction"] > 0.1
    assert chroma_steps(out).max() > 0.01


def test_gamut_fit_keeps_lightness_and_hue_and_leaves_inside_colours_alone():
    lab = np.float32([[0.6, 0.02, -0.03], [0.6, 0.30, -0.10], [0.75, -0.10, -0.16], [1.02, 0.01, 0.01]])
    before = lab.copy()
    linear, moved = look._fit_gamut(lab, look._to_linear)
    assert moved == 3
    np.testing.assert_array_equal(lab, before)
    np.testing.assert_array_equal(linear[0], look._to_linear(before[:1])[0])
    assert linear[:3].min() >= -1.1e-4 and linear[:3].max() <= 1 + 1.1e-4
    # On the edge: one channel touches the limit.
    for value in linear[1:3]:
        assert min(abs(value.min()), abs(value.max() - 1)) < 2e-3
    after = look._to_lab(np.clip(linear, 0, None))
    np.testing.assert_allclose(after[1:3, 0], before[1:3, 0], atol=2e-3)
    hue = np.arctan2(after[1:3, 2], after[1:3, 1]) - np.arctan2(before[1:3, 2], before[1:3, 1])
    assert np.abs(np.degrees(hue)).max() < 1


@pytest.mark.parametrize("left, right", [(0, 41), (0, 8), (4, 9), (132, 41)])
def test_one_surface_split_between_two_classes_gets_one_limit(left, right):
    master = np.full((120, 240, 3), [200 * 257, 25 * 257, 80 * 257], np.uint16)
    camera = np.full((120, 240, 3), [128, 55, 72], np.uint8)
    labels = np.full((120, 240), left, np.uint8)
    labels[:, 120:] = right
    audit = background_chroma.finish_background_chroma(
        master, labels, [], None, lambda: camera, sky={"status": "no_sky"}, clothing=aligned())
    assert audit["status"] == "applied"
    assert np.ptp(master[60, 10:230].astype(int), axis=0).max() == 0
    now, reference = oklab(master[60, 60:61], 65535)[0], oklab(camera[60, 60:61], 255)[0]
    # This result is a little lighter than its camera JPEG, so the limit is a little higher.
    relief = audit["lightness_relief"]["max_factor"]
    assert 1 < relief < 1.05
    assert np.hypot(*now[1:]) <= 1.5 * relief * np.hypot(*reference[1:]) + 1e-6


def wall_with_person(alpha):
    """A person on a vivid wall: labels run 5 px past the real outline, columns 100-140."""
    master = np.full((200, 300, 3), [200 * 257, 40 * 257, 170 * 257], np.uint16)
    camera = np.full((200, 300, 3), [150, 95, 140], np.uint8)
    labels = np.zeros((200, 300), np.uint8)
    labels[47:, 95:145] = 12
    matte = np.zeros((200, 300), np.float32)
    matte[52:, 100:140] = alpha
    return master, camera, labels, matte


def test_the_limit_reaches_the_real_outline_of_a_person():
    master, camera, labels, matte = wall_with_person(1)
    before = master.copy()
    background_chroma.finish_background_chroma(
        master, labels, [], matte, lambda: camera, sky={"status": "no_sky"}, clothing=aligned())
    np.testing.assert_array_equal(master[52:, 100:140], before[52:, 100:140])
    far = master[120, 20].astype(int)
    assert np.abs(far - before[120, 20]).max() > 1000
    for rim in (master[120, 99], master[120, 96], master[120, 94], master[49, 120]):
        assert np.abs(rim.astype(int) - far).max() <= 2


@pytest.mark.parametrize("alpha", [0, None])
def test_a_person_the_matte_missed_keeps_every_pixel(alpha):
    master, camera, labels, matte = wall_with_person(alpha or 0)
    before = master.copy()
    background_chroma.finish_background_chroma(
        master, labels, [], None if alpha is None else matte, lambda: camera,
        sky={"status": "no_sky"}, clothing=aligned())
    np.testing.assert_array_equal(master[labels == 12], before[labels == 12])
    assert not np.array_equal(master[120, 20], before[120, 20])


def test_furniture_the_matte_mistook_for_a_person_is_limited_like_the_rest():
    """MODNet marked half of a pedestal solid; sparing that half drew its edge."""
    master, camera, labels, matte = wall_with_person(1)
    matte[150:, 180:240] = 1
    before = master.copy()
    background_chroma.finish_background_chroma(
        master, labels, [], matte, lambda: camera, sky={"status": "no_sky"}, clothing=aligned())
    np.testing.assert_array_equal(master[52:, 100:140], before[52:, 100:140])
    assert np.ptp(master[180, 160:290].astype(int), axis=0).max() == 0
    assert np.abs(master[180, 210].astype(int) - before[180, 210]).max() > 1000


def test_a_false_matte_beside_a_person_the_matte_missed_does_not_uncover_them():
    master, camera, labels, matte = wall_with_person(0)
    matte[150:, 146:200] = 1
    before = master.copy()
    background_chroma.finish_background_chroma(
        master, labels, [], matte, lambda: camera, sky={"status": "no_sky"}, clothing=aligned())
    np.testing.assert_array_equal(master[labels == 12], before[labels == 12])
