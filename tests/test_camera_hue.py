import numpy as np
import pytest

from rawglow import camera_hue
from rawglow.clothing_colour import AlignmentError, in_gamut_linear, oklab
from rawglow.look import srgb_encode

WARP = {"status": "applied", "camera_to_master": [[1, 0, 0], [0, 1, 0]], "matches": 42, "inliers": 38}
BLUE, PINK, SKIN, GREY = (40, 80, 200), (215, 70, 150), (205, 150, 120), (128, 128, 128)


def turned(rgb, degrees):
    lab = oklab(np.uint8([rgb]), 255)
    angle = np.radians(degrees)
    a, b = lab[0, 1], lab[0, 2]
    lab[0, 1:] = a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)
    return np.rint(srgb_encode(in_gamut_linear(lab))[0] * 65535).astype(np.uint16)


def hue(lab):
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))


def scene():
    camera = np.full((160, 240, 3), GREY, np.uint8)
    master = np.full(camera.shape, 128 * 257, np.uint16)
    labels = np.zeros(camera.shape[:2], np.uint8)
    for column, (colour, degrees) in enumerate(((BLUE, -20), (PINK, 10), (SKIN, -12), (BLUE, -20))):
        block = np.s_[20:140, 10 + column * 58:56 + column * 58]
        camera[block] = colour
        master[block] = turned(colour, degrees)
    labels[:, 184:] = 2
    labels[:, 120:184] = 12  # the skin-coloured block is a person
    return master, camera, labels


def test_vivid_hues_follow_the_camera_and_protected_pixels_stay_exact():
    master, camera, labels = scene()
    before = master.copy()
    face = {"x": 24, "y": 100, "w": 12, "h": 12}
    audit = camera_hue.finish_camera_hue(
        master, labels, [face], None, lambda: camera, sky={"status": "no_sky"}, clothing=WARP)
    assert audit["status"] == "applied" and audit["policy"] == camera_hue.POLICY
    assert audit["changed_pixels"] and audit["max_rotation_deg"] <= 21
    for x in (33, 91):
        now, old, ref = (oklab(image[40:60, x - 8:x + 8], levels)
                         for image, levels in ((master, 65535), (before, 65535), (camera, 255)))
        assert np.abs(hue(now) - hue(ref)).max() < 1.0 < np.abs(hue(old) - hue(ref)).min()
        np.testing.assert_allclose(now[..., 0], old[..., 0], atol=2e-4)
        np.testing.assert_allclose(np.hypot(now[..., 1], now[..., 2]), np.hypot(old[..., 1], old[..., 2]), atol=2e-4)
    np.testing.assert_array_equal(master[:, 120:], before[:, 120:])
    np.testing.assert_array_equal(master[101:111, 25:35], before[101:111, 25:35])
    np.testing.assert_array_equal(master[:10], before[:10])
    assert audit["sectors"]["240"]["mean_camera_minus_master_deg"] == pytest.approx(20, abs=1)


def test_a_difference_too_large_to_be_rendering_is_left_alone():
    master, camera, labels = scene()
    master[20:140, 10:56] = turned(BLUE, -70)
    master[20:140, 68:114] = turned(PINK, 60)
    before = master.tobytes()
    audit = camera_hue.finish_camera_hue(
        master, labels, [], None, lambda: camera, sky={"status": "no_sky"}, clothing=WARP)
    assert audit["status"] == "no_vivid_shift" and not audit["changed_pixels"]
    assert master.tobytes() == before


def test_missing_camera_reference_leaves_the_image_exact():
    master, _, labels = scene()
    before = master.tobytes()

    def no_jpeg():
        raise AlignmentError("synthetic camera reference failure")

    audit = camera_hue.finish_camera_hue(
        master, labels, [], None, no_jpeg, sky={"status": "no_sky"}, clothing={"status": "no_person"})
    assert audit["status"] == "no_reference" and audit["reason"].startswith("synthetic")
    assert master.tobytes() == before


DIM_PILLOW = (105, 68, 50)  # a salmon pillow in lamplight, the colour of skin


def pillow(degrees=22, colour=None):
    """A dim skin-coloured object left of a person whose arm has the same colour."""
    camera = np.full((160, 240, 3), GREY, np.uint8)
    master = np.full(camera.shape, 128 * 257, np.uint16)
    labels = np.zeros(camera.shape[:2], np.uint8)
    for block in (np.s_[20:140, 10:90], np.s_[20:140, 150:230]):
        camera[block] = DIM_PILLOW
        master[block] = turned(colour or DIM_PILLOW, degrees)
    labels[:, 140:] = 12
    return master, camera, labels


def finish(master, camera, labels):
    return camera_hue.finish_camera_hue(
        master, labels, [], None, lambda: camera, sky={"status": "no_sky"}, clothing=WARP)


def test_a_dim_skin_coloured_object_follows_the_camera_and_skin_does_not():
    master, camera, labels = pillow()
    before = master.copy()
    assert finish(master, camera, labels)["status"] == "applied"
    now, ref = oklab(master[60:100, 30:70], 65535), oklab(camera[60:100, 30:70], 255)
    assert np.abs(hue(now) - hue(ref)).max() < 2
    np.testing.assert_array_equal(master[:, 140:], before[:, 140:])


def test_a_skin_coloured_object_much_lighter_than_the_camera_keeps_its_hue():
    master, camera, labels = pillow(colour=(205, 150, 120))
    before = master.tobytes()
    assert finish(master, camera, labels)["status"] == "no_vivid_shift"
    assert master.tobytes() == before


def test_nearly_grey_stays_nearly_grey_in_the_dark():
    master, camera, labels = pillow()
    camera[20:140, 10:90] = (62, 57, 55)
    master[20:140, 10:90] = turned((62, 57, 55), 22)
    before = master.tobytes()
    finish(master, camera, labels)
    assert master.tobytes() == before
