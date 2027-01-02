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


def _vivid_scene(camera_scale):
    """A vivid orange background; the camera JPEG is the same colour, darker by ``camera_scale`` (linear)."""
    from rawglow.look import srgb_decode, srgb_encode

    linear = np.broadcast_to(np.float32([0.75, 0.42, 0.05]), (80, 120, 3))
    master = np.rint(srgb_encode(linear) * 65535).astype(np.uint16)
    camera = np.rint(srgb_encode(linear * np.float32(camera_scale) * np.float32([1, 1.25, 4])) * 255).astype(np.uint8)
    labels = np.full(master.shape[:2], 41, np.uint8)  # an object that is neither plant, ground nor wall
    _, sky = identity_alignment(camera, master)
    before = master.copy()
    audit = background_chroma.finish_background_chroma(
        master, labels, [], None, lambda: camera, sky=sky, clothing={"status": "no_person"})
    ratio = (np.linalg.norm(oklab(master[40, 60], 65535)[1:]) / np.linalg.norm(oklab(camera[40, 60], 255)[1:]))
    return before, master, audit, ratio, srgb_decode


def test_a_camera_jpeg_of_similar_lightness_keeps_the_plain_limit():
    before, master, audit, ratio, _ = _vivid_scene(0.8)
    assert audit["lightness_relief"] == {"policy": background_chroma.RELIEF_POLICY, "deadband": 1.2, "max": 2.0,
                                         "relieved_pixels": 0, "max_factor": 1.0}
    assert audit["changed_pixels"] == master.shape[0] * master.shape[1]
    assert ratio == pytest.approx(background_chroma.MAX_RATIO, abs=0.01)


def test_a_much_darker_camera_jpeg_raises_the_limit_with_the_lightness():
    plain = _vivid_scene(0.8)[3]
    before, master, audit, ratio, _ = _vivid_scene(0.12)
    relief = audit["lightness_relief"]
    assert relief["relieved_pixels"] == master.shape[0] * master.shape[1]
    lightness = oklab(before[40, 60], 65535)[0] / oklab(_camera_of(0.12), 255)[0]
    assert relief["max_factor"] == pytest.approx(lightness / 1.2, rel=0.02)
    assert 1.3 < relief["max_factor"] < background_chroma.RELIEF_MAX
    assert not any(row["core_over_limit"] for row in audit["regions"].values())
    assert plain == pytest.approx(background_chroma.MAX_RATIO, abs=0.01)
    # The fruit keeps colour the plain limit would have removed, in proportion to the lightness.
    assert ratio == pytest.approx(background_chroma.MAX_RATIO * relief["max_factor"], rel=0.01)


def test_the_relief_never_exceeds_its_maximum():
    _, master, audit, ratio, _ = _vivid_scene(0.004)
    assert audit["lightness_relief"]["max_factor"] == background_chroma.RELIEF_MAX
    assert ratio == pytest.approx(background_chroma.MAX_RATIO * background_chroma.RELIEF_MAX, abs=0.01)


def _camera_of(camera_scale):
    from rawglow.look import srgb_encode

    linear = np.float32([0.75, 0.42, 0.05]) * np.float32(camera_scale) * np.float32([1, 1.25, 4])
    return np.rint(srgb_encode(linear) * 255).astype(np.uint8)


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


def test_a_window_reflecting_the_sky_is_limited_like_the_glass_around_it():
    master = np.full((80, 120, 3), [30 * 257, 105 * 257, 160 * 257], np.uint16)
    camera = np.full(master.shape, [90, 105, 125], np.uint8)
    labels = np.zeros(master.shape[:2], np.uint8)
    labels[:30, 100:] = 2  # An upper corner on a dominant facade: the sky steps do not accept it.
    _, clothing = identity_alignment(camera, master)
    audit = background_chroma.finish_background_chroma(
        master, labels, [], None, lambda: camera, sky={"status": "no_accepted_sky"}, clothing=clothing)
    assert audit["status"] == "applied"
    limit = 1.5 * np.linalg.norm(oklab(camera[0, 0], 255)[1:])
    assert np.linalg.norm(oklab(master[10, 110], 65535)[1:]) == pytest.approx(limit, abs=.0005)
    np.testing.assert_array_equal(master, np.broadcast_to(master[60, 20], master.shape))  # No edge at the label.
