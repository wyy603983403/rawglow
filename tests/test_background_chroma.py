import numpy as np
import pytest

from rawglow import background_chroma
from rawglow.clothing_colour import AlignmentError, oklab
from rawglow.people_colour import face_region
from tests.test_sky_limits import identity_alignment


def test_caps_connected_regions_and_reuses_sky_alignment(monkeypatch):
    master = np.full((60, 100, 3), [40 * 257, 120 * 257, 250 * 257], np.uint16)
    camera = np.full(master.shape, [140, 160, 190], np.uint8)
    original = master.copy()
    labels = np.full(master.shape[:2], 4, np.uint8)
    labels[:, 30:60] = 21
    labels[:, 60:70] = 6
    labels[:, 70:80] = 0
    labels[:, 80:90] = 2
    labels[:, 90:] = 12
    mask = np.zeros_like(labels, dtype=np.float32)
    mask[30:47, 13:23] = .6
    face = {"x": 50, "y": 23, "w": 6, "h": 6}
    monkeypatch.setattr(background_chroma, "align_camera", lambda *_: pytest.fail("N5 alignment already available"))
    _, sky = identity_alignment(camera, master)
    audit = background_chroma.finish_background_chroma(
        master, labels, [face], mask, lambda: camera, sky=sky, clothing={"status": "no_person"})
    assert audit["policy"] == background_chroma.POLICY
    assert all(row["changed_pixels"] and not row["core_over_limit"] for row in audit["regions"].values())
    np.testing.assert_array_equal(master[:, 80:], original[:, 80:])
    np.testing.assert_array_equal(master[mask > 0], original[mask > 0])
    rect = face_region(master.shape, face)
    np.testing.assert_array_equal(master[rect], original[rect])
    index = (15, [10, 40, 65, 75])
    y = oklab(master[index], 65535)
    ref = oklab(camera[index], 255)
    before = oklab(original[index], 65535)
    np.testing.assert_allclose(y[:, 0], before[:, 0], atol=.0001)
    assert np.all(np.linalg.norm(y[:, 1:], axis=1) <= 1.5 * np.linalg.norm(ref[:, 1:], axis=1) + 1e-6)
    assert not np.array_equal(master[15, 29], master[15, 10])


@pytest.mark.parametrize("target", [True, False])
def test_failed_reference_or_no_region_leaves_image_exact(target):
    master = np.full((60, 100, 3), 12000, np.uint16)
    labels = np.full(master.shape[:2], 4 if target else 12, np.uint8)
    before = master.tobytes()

    def no_jpeg():
        if not target:
            pytest.fail("No mapped background material")
        raise AlignmentError("synthetic camera reference failure")

    audit = background_chroma.finish_background_chroma(
        master, labels, [], None, no_jpeg, sky={"status": "no_sky"}, clothing={"status": "no_person"})
    assert audit["status"] == ("no_reference" if target else "no_regions")
    assert not audit["changed_pixels"]
    assert master.tobytes() == before
