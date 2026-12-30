"""Synthetic lightness and pixel guards for the native N7 stage."""

import numpy as np
import pytest

from rawglow import backlit_subject as backlit
from rawglow.clothing_colour import oklab

FACE = {"x": 40, "y": 38, "w": 26, "h": 32}


def scene(subject=48, background=210):
    master = np.full((112, 128, 3), background * 257, np.uint16)
    alpha = np.zeros(master.shape[:2], np.float32)
    alpha[21:103, 22:103] = 1
    master[alpha > .35] = subject * 257
    return master, alpha


def test_trigger_picks_dark_faces_and_treats_the_background_threshold_as_inclusive():
    assert backlit.is_dark_subject({"face_L": .549, "gap_L": .15})
    assert not backlit.is_dark_subject({"face_L": .55, "gap_L": .20})
    assert not backlit.is_dark_subject({"face_L": .43, "gap_L": .1499})
    assert not backlit.is_dark_subject({"face_L": None, "gap_L": .25})
    assert not backlit.is_dark_subject({"face_L": .43, "gap_L": None})


@pytest.mark.parametrize(("subject", "background"), [(150, 232), (62, 75)])
def test_not_triggered_changes_no_pixel_bytes(subject, background):
    master, alpha = scene(subject, background)
    original = master.tobytes()

    audit = backlit.finish_backlit_subject(master, [FACE], lambda rgb: (alpha, None))

    assert not audit["triggered"] and audit["status"] == "not_backlit"
    assert audit["before"]["face_L"] is not None and audit["before"]["gap_L"] is not None
    assert audit["changed_pixels"] == 0 and master.tobytes() == original


def test_no_face_leaves_bytes_unchanged_and_skips_the_finished_matte():
    master, _ = scene()
    original = master.tobytes()
    audit = backlit.finish_backlit_subject(master, [], lambda _: pytest.fail("no face must skip MODNet"))
    assert not audit["triggered"] and audit["status"] == "no_face"
    assert audit["before"]["face_L"] is None and audit["changed_pixels"] == 0
    assert master.tobytes() == original


def test_lift_is_bounded_and_feathered_and_keeps_highlights_and_exterior_exact():
    master, alpha = scene()
    master[72:87, 43:72] = 240 * 257
    master[:, :22] = 60 * 257  # dark background beside this edge: the lift must fade
    before = master.copy()
    evidence = {"device": 1}
    audit = backlit.finish_backlit_subject(master, [FACE], lambda rgb: (alpha, evidence))

    assert audit["policy"] == backlit.POLICY and audit["status"] == "applied" and audit["triggered"]
    assert audit["modnet"] == evidence
    assert audit["after"]["face_L"] > audit["before"]["face_L"]
    old, new = (oklab(rgb, 65535)[..., 0] for rgb in (before, master))
    change = new - old
    assert 0.099 < change.max() <= .10
    assert audit["max_delta_L"] == pytest.approx(float(change.max()))
    assert 0. < change[57, 22] < change[57, 42] < .10
    np.testing.assert_array_equal(master[alpha <= .35], before[alpha <= .35])
    np.testing.assert_array_equal(master[old >= .76], before[old >= .76])
    assert audit["changed_pixels"] == np.count_nonzero(np.any(master != before, axis=2))


def test_a_pinhole_in_the_matte_leaves_no_dark_spot_but_a_real_gap_stays():
    master, alpha = scene()
    expected = master.copy()
    backlit.finish_backlit_subject(expected, [FACE], lambda rgb: (alpha, None))

    holed = alpha.copy()
    holed[84:87, 70:73] = 0
    spotted = master.copy()
    audit = backlit.finish_backlit_subject(spotted, [FACE], lambda rgb: (holed, None))
    assert audit["closed_gap_fraction"] > 0
    np.testing.assert_allclose(spotted.astype(int), expected.astype(int), atol=300)

    gap = alpha.copy()
    gap[76:96, 66:86] = 0
    open_gap = master.copy()
    audit = backlit.finish_backlit_subject(open_gap, [FACE], lambda rgb: (gap, None))
    assert audit["closed_gap_fraction"] < .003  # only its corners are rounded
    np.testing.assert_array_equal(open_gap[80:92, 70:82], master[80:92, 70:82])


def test_no_dark_outline_against_a_bright_sky_but_a_dark_background_keeps_the_fade():
    master, alpha = scene(background=235)
    before = oklab(master, 65535)[..., 0]
    audit = backlit.finish_backlit_subject(master, [FACE], lambda rgb: (alpha, None))
    change = oklab(master, 65535)[..., 0] - before
    assert audit["status"] == "applied"
    assert change[60, 22] > .95 * change[60, 60] and np.all(change[alpha == 0] == 0)

    master, alpha = scene(background=235)
    master[:, :22] = 60 * 257
    before = oklab(master, 65535)[..., 0]
    audit = backlit.finish_backlit_subject(master, [FACE], lambda rgb: (alpha, None))
    change = oklab(master, 65535)[..., 0] - before
    assert audit["status"] == "applied"
    assert change[60, 22] < .2 * change[60, 60] and np.all(change[alpha == 0] == 0)


def test_a_long_slit_in_the_matte_leaves_no_dark_streak():
    master, alpha = scene()
    expected = master.copy()
    backlit.finish_backlit_subject(expected, [FACE], lambda rgb: (alpha, None))

    alpha[45:95, 80:84] = 0
    audit = backlit.finish_backlit_subject(master, [FACE], lambda rgb: (alpha, None))
    assert audit["closed_gap_fraction"] > 0
    np.testing.assert_allclose(master.astype(int), expected.astype(int), atol=300)


def stall():
    """A person (left) whose matte also covers a large pile of goods and a small bag."""
    master = np.full((200, 400, 3), 210 * 257, np.uint16)
    alpha = np.zeros((200, 400), np.float32)
    alpha[30:190, 30:110] = 1  # person
    alpha[60:190, 110:380] = 1  # goods touching the person
    alpha[10:30, 50:80] = 1  # hat
    master[alpha > 0] = 48 * 257
    labels = np.zeros((200, 400), np.uint8)
    labels[30:190, 30:110] = 12
    return master, alpha, labels, {"x": 50, "y": 40, "w": 40, "h": 50}


def lift(master, alpha, labels, face):
    out = master.copy()
    audit = backlit.finish_backlit_subject(out, [face], lambda rgb: (alpha, None), labels)
    return oklab(out, 65535)[..., 0] - oklab(master, 65535)[..., 0], audit


def test_goods_in_the_matte_are_not_lifted_and_the_person_is_lifted_as_before():
    master, alpha, labels, face = stall()
    plain, _ = lift(master, alpha, None, face)
    change, audit = lift(master, alpha, labels, face)

    assert plain[120, 250] > .05  # the matte alone lifts the goods
    assert audit["objects_left_out"]["status"] == "left_out"
    assert audit["objects_left_out"]["objects"] == 1
    np.testing.assert_array_equal(change[62:188, 120:], 0)
    np.testing.assert_allclose(change[35:185, 35:105], plain[35:185, 35:105], atol=1e-6)
    np.testing.assert_allclose(change[12:28, 52:78], plain[12:28, 52:78], atol=1e-6)  # a hat stays
    ramp = change[130, 104:122]  # no new hard edge between the person and the goods
    assert np.all(np.diff(ramp) <= 1e-6) and np.abs(np.diff(ramp)).max() < .6 * plain[130, 108]


def test_labels_that_miss_the_person_leave_the_lift_unchanged():
    master, alpha, labels, face = stall()
    plain, _ = lift(master, alpha, None, face)
    change, audit = lift(master, alpha, np.zeros_like(labels), face)
    assert audit["objects_left_out"] == {"status": "person_not_labelled"}
    np.testing.assert_array_equal(change, plain)


def test_labels_that_agree_with_the_matte_leave_the_lift_unchanged():
    master, alpha, labels, face = stall()
    alpha[:, 110:] = 0
    master[:, 110:] = 210 * 257
    plain, _ = lift(master, alpha, None, face)
    change, audit = lift(master, alpha, labels, face)
    assert audit["objects_left_out"] == {"status": "none", "objects": 0, "matte_fraction": 0.}
    np.testing.assert_array_equal(change, plain)
