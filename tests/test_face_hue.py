"""Check the one-sided face correction against synthetic faces."""

import numpy as np
import pytest

from rawglow.clothing_colour import in_gamut_linear, oklab
from rawglow.face_hue import LIFTED_EXCESS, YELLOW_LIMIT, finish_face_hue
from rawglow.look import srgb_encode
from rawglow.people_colour import face_oval

ALIGNMENT = {"status": "applied", "camera_to_master": [[1, 0, 0], [0, 1, 0]]}
SHAPE = (300, 260)
FACE = {"x": 60, "y": 50, "w": 130, "h": 170}
PEOPLE = np.full(SHAPE, 12, np.uint8)
MATTE = np.ones(SHAPE, np.float32)


def flat(hue, chroma=.06, light=.62, levels=65535):
    """A picture of one OKLab colour; ``hue`` and ``chroma`` may vary per pixel."""
    lab = np.empty((*SHAPE, 3), np.float32)
    lab[..., 0], lab[..., 1] = light, chroma * np.cos(np.radians(hue))
    lab[..., 2] = chroma * np.sin(np.radians(hue))
    rgb = srgb_encode(in_gamut_linear(lab.reshape(-1, 3))).reshape(lab.shape)
    return np.rint(rgb * levels).astype(np.uint16 if levels > 255 else np.uint8)


def polar(rgb, where):
    _, a, b = np.median(oklab(rgb[where], 65535).reshape(-1, 3), axis=0)
    return float(np.degrees(np.arctan2(b, a))), float(np.hypot(a, b))


def run(master, camera, labels=PEOPLE, matte=MATTE, faces=(FACE,), alignment=ALIGNMENT):
    out = master.copy()
    return out, finish_face_hue(out, labels, list(faces), matte, lambda: camera, alignment)


def middle(y=135, x=125, r=12):
    return np.s_[y - r:y + r, x - r:x + r]


def test_a_yellow_face_moves_back_toward_the_camera():
    master = flat(66)
    out, audit = run(master, flat(45, levels=255))
    assert audit["status"] == "applied"
    hue, chroma = polar(out, middle())
    assert hue == pytest.approx(66 - .85 * 21, abs=1.5)
    assert chroma == pytest.approx(.06, abs=.002)
    region, oval = face_oval(master.shape, FACE)
    untouched = np.ones(SHAPE, bool)
    untouched[region] = oval == 0
    np.testing.assert_array_equal(out[untouched], master[untouched])


def test_a_yellow_camera_never_makes_a_face_yellower_than_the_limit():
    fine = flat(56)
    out, _ = run(fine, flat(80, levels=255))
    np.testing.assert_array_equal(out, fine)
    red, _ = run(flat(35), flat(80, levels=255))
    assert 44 < polar(red, middle())[0] <= YELLOW_LIMIT


def test_a_blotch_fades_but_the_rest_of_the_face_keeps_its_chroma():
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    blotch = np.exp(-((yy - 165) ** 2 + (xx - 155) ** 2) / (2 * 14 ** 2))
    master = flat(52, .055 + .035 * blotch)
    out, _ = run(master, flat(52, .045, levels=255))
    assert polar(out, middle(165, 155, 4))[1] < .9 * polar(master, middle(165, 155, 4))[1]
    assert polar(out, middle(100, 100, 6))[1] == pytest.approx(polar(master, middle(100, 100, 6))[1], abs=.001)


def test_background_and_cool_colours_in_the_oval_stay():
    labels, matte, hue = PEOPLE.copy(), MATTE.copy(), np.full(SHAPE, 66.)
    labels[:, 170:], matte[:, 170:] = 0, 0
    hue[:90] = 250  # blue hat
    master = flat(hue)
    out, _ = run(master, flat(45, levels=255), labels, matte)
    np.testing.assert_array_equal(out[:, 176:], master[:, 176:])
    np.testing.assert_array_equal(out[:80], master[:80])
    assert polar(out, middle())[0] < 55


@pytest.mark.parametrize("camera", [flat(45, .015, levels=255), flat(200, levels=255)])
def test_a_grey_or_foreign_camera_colour_is_not_followed(camera):
    master = flat(66)
    out, audit = run(master, camera)
    assert audit["changed_pixels"] == 0
    np.testing.assert_array_equal(out, master)


def test_a_lifted_dark_face_keeps_the_saturation_of_the_camera():
    # Same exposure change for all: lightness and chroma both 1.6 times the camera's.
    camera = flat(0, .012, .38, levels=255)
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    cheek = np.exp(-((yy - 165) ** 2 + (xx - 155) ** 2) / (2 * 14 ** 2))
    master = flat(0, .0192 * (1 + .9 * cheek), .608)
    out, audit = run(master, camera)
    assert audit["faces"][0]["status"] == "applied"
    spot, rest = middle(165, 155, 4), middle(95, 100, 6)
    assert polar(master, spot)[1] > .034
    assert polar(out, spot)[1] < 1.15 * LIFTED_EXCESS * .0192
    assert polar(out, spot)[0] == pytest.approx(0, abs=3)
    assert polar(out, rest)[1] == pytest.approx(.0192, abs=.001)
    # A face that was not lifted stays, and so does a lifted one with the camera's saturation.
    for same in (flat(0, .034, .40), flat(0, .0192, .608)):
        np.testing.assert_array_equal(run(same, camera)[0], same)


def test_a_lifted_dim_face_turns_toward_a_clear_skin_hue_but_never_redder():
    # Lifted 1.2 times, and too grey in the camera for single pixels to give a hue.
    camera = flat(42, .018, .48, levels=255)
    out, _ = run(flat(20, .034, .58), camera)
    hue, chroma = polar(out, middle())
    assert 36 < hue < 43
    assert chroma < 1.05 * LIFTED_EXCESS * .018 * .58 / .48
    yellow, _ = run(flat(60, .021, .58), camera)
    assert polar(yellow, middle())[0] == pytest.approx(60, abs=1)
    # Not lifted, no colour in the camera, or a cast instead of skin: the hue stays.
    for master, other in ((flat(20, .021, .49), camera),
                          (flat(20, .008, .58), flat(42, .006, .48, levels=255)),
                          (flat(20, .021, .58), flat(200, .018, .48, levels=255))):
        assert polar(run(master, other)[0], middle())[0] == pytest.approx(20, abs=2)


def test_the_change_has_no_visible_outline():
    out, _ = run(flat(66), flat(45, levels=255))
    _, a, b = np.moveaxis(oklab(out, 65535), -1, 0)
    hue = np.degrees(np.arctan2(b, a))
    assert max(np.abs(np.diff(hue, axis=0)).max(), np.abs(np.diff(hue, axis=1)).max()) < 3


def test_small_faces_missing_faces_and_missing_camera_change_nothing():
    master, camera = flat(66), flat(45, levels=255)
    for kwargs, status in (({"faces": [{"x": 60, "y": 50, "w": 18, "h": 20}]}, "unchanged"),
                           ({"faces": []}, "no_face"),
                           ({"alignment": {"status": "fallback_n3b", "reason": "no match"}}, "no_reference")):
        out, audit = run(master, camera, **kwargs)
        assert audit["status"] == status and audit["changed_pixels"] == 0
        np.testing.assert_array_equal(out, master)
