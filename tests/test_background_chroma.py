import numpy as np
import pytest

from rawglow import background_chroma
from rawglow.chroma_cap import colour_cap
from rawglow.clothing_colour import AlignmentError, oklab
from tests.test_sky_limits import identity_alignment


def test_caps_connected_regions_and_reuses_sky_alignment(monkeypatch):
    master = np.full((60, 100, 3), [40 * 257, 120 * 257, 250 * 257], np.uint16)
    camera = np.full(master.shape, [140, 160, 190], np.uint8)
    original = master.copy()
    labels = np.full(master.shape[:2], 4, np.uint8)
    labels[:, 30:60] = 21
    labels[:, 60:70] = 6
    labels[:, 70:75] = 0
    labels[:, 75:80] = 41
    labels[:, 80:90] = 2
    labels[:, 90:] = 12
    mask = np.zeros_like(labels, dtype=np.float32)
    mask[30:47, 13:23] = 1
    face = {"x": 50, "y": 23, "w": 6, "h": 6}
    monkeypatch.setattr(background_chroma, "align_camera", lambda *_: pytest.fail("N5 alignment already available"))
    _, sky = identity_alignment(camera, master)
    audit = background_chroma.finish_background_chroma(
        master, labels, [face], mask, lambda: camera, sky=sky, clothing={"status": "no_person"})
    assert audit["policy"] == background_chroma.POLICY
    assert not any(row["core_over_limit"] for row in audit["regions"].values())
    assert {name for name, row in audit["regions"].items() if row["changed_pixels"]} == set(
        background_chroma.REGIONS) - {"person_edge"}  # these people have no matte
    np.testing.assert_array_equal(master[:, 80:], original[:, 80:])
    np.testing.assert_array_equal(master[30:47, 13:23], np.broadcast_to(master[57, 10], (17, 10, 3)))  # matte alone
    rect = np.s_[23:29, 50:56]  # Nobody segmented this face: its box stays whole.
    np.testing.assert_array_equal(master[rect], original[rect])
    index = (15, [10, 40, 65, 72, 77])
    y = oklab(master[index], 65535)
    ref = oklab(camera[index], 255)
    before = oklab(original[index], 65535)
    np.testing.assert_allclose(y[:, 0], before[:, 0], atol=.0001)
    assert np.all(np.linalg.norm(y[:, 1:], axis=1) <= 1.5 * np.linalg.norm(ref[:, 1:], axis=1) + 1e-6)
    np.testing.assert_array_equal(master[57, 10:78], np.broadcast_to(master[57, 10], (68, 3)))  # no class borders
    assert not np.array_equal(master[57, 79], master[57, 77])  # fades out toward the sky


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


# Dark pixels whose 16-bit rounding lands within a float32 step of the limit.
ON_THE_LIMIT = [
    ([356, 4, 1750], [6, 7, 7], 1.500556230545044),
    ([515, 56, 2424], [11, 9, 10], 1.500345230102539),
    ([499, 175, 1892], [5, 4, 5], 1.500096321105957),
    ([338, 42, 1988], [8, 11, 8], 1.500036358833313),
    ([418, 131, 1840], [8, 10, 10], 1.5019623041152954),
    ([20, 54, 1727], [5, 8, 7], 1.5003970861434937),
]


@pytest.mark.parametrize("source, camera, cap", ON_THE_LIMIT)
def test_full_weight_pixels_never_pass_the_checked_limit_by_a_rounding_step(source, camera, cap):
    # One such pixel among the 24 million of a night photo rejected the whole photo.
    cap = np.float32([cap])
    _, c0, _, c2, *_ = colour_cap(np.uint16([source]), np.uint8([camera]), cap, np.ones(1, np.float32))
    assert not (c2 > c0 * cap + 1e-6).any()
