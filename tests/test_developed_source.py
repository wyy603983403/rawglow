import numpy as np
import tifffile

from rawglow.core.developed_source import read_capture_metadata


def _tiff(path, make, extra=()):
    tifffile.imwrite(path, np.zeros((4, 4), np.uint16),
                     extratags=[(271, "s", 0, make, True), (272, "s", 0, "MODEL", True), *extra])


def _fallback(path):
    raise AssertionError("TIFF-based RAW must not need the fallback reader")


def test_panasonic_iso_comes_from_its_own_ifd0_tag(tmp_path):
    _tiff(tmp_path / "a.tif", "Panasonic", [(23, "H", 1, 200, True)])
    assert read_capture_metadata(tmp_path / "a.tif", _fallback)["iso"] == 200


def test_other_makes_do_not_read_tag_0x17(tmp_path):
    _tiff(tmp_path / "b.tif", "Canon", [(23, "H", 1, 200, True)])
    assert read_capture_metadata(tmp_path / "b.tif", _fallback)["iso"] is None
