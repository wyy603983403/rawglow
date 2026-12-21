"""The python-lcms2 backend (used where no Little CMS C ABI is exported) matches ctypes."""

from __future__ import annotations

import numpy as np
import pytest

from rawglow.core import float_color as fc

lcms2 = pytest.importorskip("lcms2")


def _ctypes_or_skip():
    try:
        fc._library()
    except RuntimeError:
        pytest.skip("no Little CMS C ABI on this host")


def test_conversion_matches_the_ctypes_backend():
    _ctypes_or_skip()
    from PIL import ImageCms

    srgb = fc.srgb_profile_bytes()
    lab_d50 = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rgb = np.random.default_rng(7).uniform(-0.1, 1.2, (130, 17, 3)).astype(np.float32)
    expected, _ = fc.convert_rgb_float(rgb, srgb, lab_d50)
    actual, record = fc._convert_with_python_lcms2(fc._python_lcms2(), rgb, srgb, lab_d50)
    assert record["engine"] == "Little CMS (python-lcms2)"
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)


def test_reference_profile_colour_tags_match_the_ctypes_backend(monkeypatch):
    _ctypes_or_skip()
    expected = fc._profile_tags(fc._darktable_srgb_reference())
    fc._darktable_srgb_reference.cache_clear()
    monkeypatch.setattr(fc, "_ctypes_unavailable", lambda: True)
    try:
        actual = fc._profile_tags(fc._darktable_srgb_reference())
    finally:
        fc._darktable_srgb_reference.cache_clear()
    for tag in (b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC", b"wtpt", b"chad"):
        assert actual[tag] == expected[tag], tag
