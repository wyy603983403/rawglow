import numpy as np
import pytest

from rawglow import sheer_clothing
from tests.test_sky_limits import identity_alignment


def test_connected_fabric_changes_and_preserves_background_skin_and_small_components():
    master = np.full((100, 160, 3), [25 * 257, 110 * 257, 225 * 257], np.uint16)
    camera = np.full(master.shape, [75, 130, 181], np.uint8)
    labels = np.zeros(master.shape[:2], np.uint8)
    labels[20:78, 12:58] = 12
    labels[20:78, 58:79] = 81
    labels[20:78, 130:145] = 81
    camera[28:42, 64:70] = [200, 150, 112]
    matte = np.ones_like(labels, dtype=np.float32)
    matte[51:62, 67:73] = .499
    original = master.copy()
    _, alignment = identity_alignment(camera, master)
    audit = sheer_clothing.finish_sheer_clothing(
        master, labels, [], matte, lambda: camera, {**alignment, "status": "applied"})
    changed = np.any(master != original, axis=2)
    assert audit["policy"] == sheer_clothing.POLICY
    assert audit["changed_pixels"] == changed.sum() > 0
    assert changed[24:75, 59:76].any()
    assert not changed[labels != 81].any()
    assert not changed[28:42, 64:70].any()
    assert not changed[matte < .5].any()
    assert not changed[:, 130:].any()


@pytest.mark.parametrize(("person", "registered"), [(False, True), (True, False)])
def test_no_person_or_failed_alignment_keeps_original_bytes(person, registered):
    master = np.full((50, 50, 3), 31000, np.uint16)
    labels = np.full(master.shape[:2], 12 if person else 81, np.uint8)
    matte = np.ones_like(labels, dtype=np.float32)
    before = master.tobytes()
    audit = sheer_clothing.finish_sheer_clothing(
        master, labels, [], matte, lambda: pytest.fail("no usable clothing reference"),
        {"status": "applied" if registered else "fallback_n3b", "reason": "registration failed"})
    assert audit["status"] == ("no_reference" if person else "no_person")
    assert not audit["changed_pixels"]
    assert master.tobytes() == before
