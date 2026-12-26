"""The camera-referenced steps must not draw a face box or a frame into the photograph."""

import numpy as np
import pytest

from rawglow import background_chroma, camera_hue, sky_limits
from rawglow.clothing_colour import EDGE_MARGIN, camera_valid, oklab
from rawglow.look import LOOK_PRESETS, apply_look
from rawglow.people_colour import OUTLINE_POLICY, face_protection

SHAPE = (240, 360, 3)
FACE = {"x": 140, "y": 80, "w": 60, "h": 70}
HEAD = np.s_[85:145, 155:185]
GRASS, WALL, SKY = 9, 0, 2


def aligned(margin=0):
    return {"status": "applied", "camera_to_master": [[1, 0, margin], [0, 1, margin]], "matches": 42, "inliers": 38}


def photo(label, rgb16, camera_rgb, margin=0):
    master = np.full(SHAPE, rgb16, np.uint16)
    camera = np.full((SHAPE[0] - 2 * margin, SHAPE[1] - 2 * margin, 3), camera_rgb, np.uint8)
    labels = np.full(SHAPE[:2], label, np.uint8)
    matte = np.zeros(SHAPE[:2], np.float32)
    return master, camera, labels, matte


def run(step, master, camera, labels, faces, matte, margin=0):
    clothing = aligned(margin)
    if step == "sky":
        return sky_limits.finish_sky(master, labels, faces, matte, lambda: camera, clothing=clothing)
    if step == "background":
        return background_chroma.finish_background_chroma(
            master, labels, faces, matte, lambda: camera, sky={"status": "no_sky"}, clothing=clothing)
    return camera_hue.finish_camera_hue(
        master, labels, faces, matte, lambda: camera, sky={"status": "no_sky"}, clothing=clothing)


CASES = {
    "sky": (SKY, [70 * 257, 110 * 257, 215 * 257], [155, 173, 197]),
    "background": (GRASS, [60 * 257, 170 * 257, 20 * 257], [120, 140, 100]),
    "hue": (WALL, [190 * 257, 60 * 257, 120 * 257], [180, 60, 170]),
}


@pytest.mark.parametrize("step", CASES)
def test_background_inside_a_face_box_matches_the_background_outside(step):
    master, camera, labels, matte = photo(*CASES[step])
    matte[HEAD] = 1
    before = master.copy()
    assert run(step, master, camera, labels, [FACE], matte)["status"] == "applied"
    np.testing.assert_array_equal(master[HEAD], before[HEAD])
    beside, far = master[115, 143].astype(int), master[115, 40].astype(int)
    assert np.abs(far - before[115, 40].astype(int)).max() > 1000
    assert np.abs(beside - far).max() <= 300


@pytest.mark.parametrize("step", CASES)
def test_a_face_nobody_segmented_keeps_its_box_with_a_soft_border(step):
    master, camera, labels, matte = photo(*CASES[step])
    before = master.copy()
    run(step, master, camera, labels, [FACE], matte)
    np.testing.assert_array_equal(master[90:140, 150:190], before[90:140, 150:190])
    row = oklab(master[115, 100:240], 65535)
    total = np.linalg.norm(row[0] - row[70])
    assert np.linalg.norm(np.diff(row, axis=0), axis=1).max() < 0.35 * total


@pytest.mark.parametrize("step", CASES)
def test_the_rim_outside_the_camera_preview_is_corrected_too(step):
    margin = 4
    master, camera, labels, matte = photo(*CASES[step], margin=margin)
    run(step, master, camera, labels, [], matte, margin)
    inner = master[120, 180].astype(int)
    for rim in (master[0, 180], master[-1, 180], master[120, 0], master[120, -1], master[0, 0]):
        assert np.abs(rim.astype(int) - inner).max() <= 300


def test_the_rim_is_bounded():
    warp = np.float64([[1, 0, 50], [0, 1, 0]])
    valid = camera_valid((100, 100), warp, (200, 100))
    margin = round(EDGE_MARGIN * 100)
    assert valid[50, 50 - margin] and not valid[50, 50 - margin - 1]
    assert valid[50, 149 + margin] and not valid[50, 150 + margin]


def test_face_protection_separates_people_from_unsegmented_boxes():
    labels = np.zeros(SHAPE[:2], np.uint8)
    matte = np.zeros(SHAPE[:2], np.float32)
    matte[HEAD] = 1
    statue = {"x": 280, "y": 80, "w": 40, "h": 40}
    people, boxes = face_protection(SHAPE, (180, 120), [FACE, statue], labels, matte)
    assert people.shape == boxes.shape == (120, 180)
    assert people[57, 85] == 1 and people[57, 72] == 0 and not people[:, 130:].any()
    assert boxes[50, 150] == 1 and not boxes[:, :120].any()


def test_no_coloured_rim_follows_the_outline_of_a_face():
    # Coarse person labels and faint matte alpha both run past the real outline.
    master, camera, labels, matte = photo(*CASES["hue"])
    labels[70:160, 141:199] = 12
    matte[70:160, 141:199] = 0.2
    matte[HEAD] = 1
    before = master.copy()
    run("hue", master, camera, labels, [FACE], matte)
    np.testing.assert_array_equal(master[90:140, 160:180], before[90:140, 160:180])
    rim, far = master[115, 147].astype(int), master[115, 40].astype(int)
    assert np.abs(rim - far).max() <= 300


def test_a_face_only_oneformer_found_is_still_protected():
    labels = np.zeros(SHAPE[:2], np.uint8)
    labels[HEAD] = 12
    people, boxes = face_protection(SHAPE, SHAPE[1::-1], [FACE], labels, np.zeros(SHAPE[:2], np.float32))
    assert people[115, 170] == 1 and people[115, 145] == 0 and not boxes.any()


# Plain backgrounds the look itself treats by class or by hue, before any camera step.
LOOK_CASES = {
    "grass": (GRASS, [44000, 47000, 14000]),
    "red wall": (WALL, [45000, 30000, 30000]),
    "sky": (SKY, [22000, 33000, 50000]),
}


@pytest.mark.parametrize("case", LOOK_CASES)
def test_the_look_draws_no_face_box_into_the_background(case):
    label, colour = LOOK_CASES[case]
    rgb, _, labels, matte = photo(label, colour, 0)
    matte[HEAD] = 1
    options = dict(faces=[FACE], reference_median=0.4, protect_people=True, face_reference=True)
    out, audit = apply_look(rgb, LOOK_PRESETS["rich"], matte=matte, scene_labels=labels, **options)
    assert audit["people_colour_protection"]["policy"] == OUTLINE_POLICY
    lab = oklab(out[100:130].reshape(-1, 3), 65535).reshape(30, SHAPE[1], 3)
    far = lab[:, 20:60].mean(axis=(0, 1))
    beside = np.concatenate([lab[:, 128:150], lab[:, 190:212]], axis=1)
    assert np.abs(beside[..., 1:] - far[1:]).max() < 0.004


def test_the_look_still_protects_the_face_itself():
    rgb, _, labels, matte = photo(GRASS, [42000, 26000, 15000], 0)
    matte[HEAD] = 1
    options = dict(faces=[FACE], reference_median=0.4, protect_people=True, face_reference=True, matte=matte)
    out, _ = apply_look(rgb, LOOK_PRESETS["rich"], scene_labels=labels, **options)
    box, _ = apply_look(rgb, LOOK_PRESETS["rich"], **options)
    inside = np.s_[95:135, 162:178]
    assert np.abs(out[inside].astype(int) - box[inside].astype(int)).max() <= 300
