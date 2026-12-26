"""Check body skin protection against synthetic masks and colours."""

import numpy as np
import pytest

from rawglow.body_skin_colour import finish_body_skin
from rawglow.clothing_colour import oklab
from rawglow.people_colour import face_oval

ALIGNMENT = {"status": "applied", "camera_to_master": [[1, 0, 0], [0, 1, 0]]}


def test_shifts_body_skin_while_preserving_faces_and_non_skin_clothing():
    camera = np.empty((40, 56, 3), np.uint8)
    camera[:, :36] = (185, 150, 110)
    camera[:, 36:] = (35, 151, 220)
    pixels = camera.astype(np.uint16) * 257
    pixels[:, :36] = np.uint16([212, 145, 99]) * 257
    before = pixels.copy()
    labels = np.full(camera.shape[:2], 12, np.uint8)
    labels[:, :7] = 3
    face = {"x": 15, "y": 4, "w": 12, "h": 8}

    audit = finish_body_skin(pixels, labels, [face], lambda: camera, ALIGNMENT)

    assert audit["status"] == "applied" and audit["changed_pixels"] > 0
    region, oval = face_oval(pixels.shape, face)
    np.testing.assert_array_equal(pixels[region][oval >= 1], before[region][oval >= 1])
    assert np.any(pixels[12, 27] != before[12, 27])  # a corner of the box is neck, not face
    np.testing.assert_array_equal(pixels[:, 36:], before[:, 36:])
    np.testing.assert_array_equal(pixels[:, :7], before[:, :7])

    sample = (32, 20)
    def hue(value, levels):
        _, a, b = oklab(value, levels)
        return np.arctan2(b, a)

    target = hue(camera[sample], 255)
    old_gap = abs(hue(before[sample], 65535) - target)
    new_gap = abs(hue(pixels[sample], 65535) - target)
    assert 1 - new_gap / old_gap == pytest.approx(.73, abs=.03)


def test_neck_changes_gradually_from_the_face_outline_down():
    camera = np.full((400, 300, 3), (185, 150, 110), np.uint8)
    pixels = np.full(camera.shape, (212, 145, 99), np.uint16) * 257
    face = {"x": 80, "y": 60, "w": 140, "h": 180}
    finish_body_skin(pixels, np.full(camera.shape[:2], 12, np.uint8), [face], lambda: camera, ALIGNMENT)

    _, a, b = np.moveaxis(oklab(pixels[8:-8, 8:-8], 65535), -1, 0)
    hue = np.degrees(np.arctan2(b, a))
    total = hue.max() - hue.min()
    assert total > 5
    assert max(np.abs(np.diff(hue, axis=0)).max(), np.abs(np.diff(hue, axis=1)).max()) < .15 * total


@pytest.mark.parametrize("clothing, status", [({"status": "no_person"}, "no_person"),
    ({"status": "fallback_n3b", "reason": "registration failed"}, "no_reference")])
def test_no_person_or_no_camera_alignment_leaves_master_unchanged(clothing, status):
    pixels = np.full((30, 40, 3), 19286, np.uint16)
    before = pixels.tobytes()
    labels = np.zeros(pixels.shape[:2], np.uint8)
    if status == "no_reference":
        labels[:] = 12
    audit = finish_body_skin(pixels, labels, [], lambda: pytest.fail("camera must not be reloaded"), clothing)
    assert audit["status"] == status and audit["changed_pixels"] == 0
    assert pixels.tobytes() == before
