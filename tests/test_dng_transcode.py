"""LinearRaw lossless-JPEG DNGs are rewritten uncompressed with tags and pixels intact."""

from __future__ import annotations

import struct

import numpy as np
import pytest
import tifffile

from rawglow import dng_transcode


def _linear_dng(path, compression):
    data = np.arange(6 * 8 * 3, dtype=np.uint16).reshape(6, 8, 3)
    table = np.repeat(np.arange(0, 65536, 64, dtype=np.uint16), 4)[:4096]
    tifffile.imwrite(path, data, photometric="rgb", tile=(16, 16), compression=None,
                     extratags=[(50712, 3, len(table), table.tolist(), False)])
    # Relabel as DNG LinearRaw (and lossless JPEG); the patcher never decodes the payload.
    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        offsets = {262: tags[262].valueoffset, 259: tags[259].valueoffset}
    with open(path, "r+b") as handle:
        for code, value in ((262, 34892), (259, compression)):
            handle.seek(offsets[code])
            handle.write(struct.pack("<H", value))
    return data, table


def test_only_linear_raw_lossless_jpeg_needs_a_rewrite(tmp_path):
    plain = tmp_path / "plain.dng"
    _linear_dng(plain, 1)
    assert not dng_transcode.needs_transcode(plain)
    jpeg = tmp_path / "jpeg.dng"
    _linear_dng(jpeg, 7)
    assert dng_transcode.needs_transcode(jpeg)
    other = tmp_path / "photo.arw"
    other.write_bytes(jpeg.read_bytes())
    assert not dng_transcode.needs_transcode(other)


def test_rewrite_keeps_tags_and_inverts_the_linearization_table(tmp_path, monkeypatch):
    source = tmp_path / "in.dng"
    codes, table = _linear_dng(source, 7)

    class FakeRaw:
        raw_image_visible = np.concatenate([table[codes], np.zeros((6, 8, 1), np.uint16)], axis=2)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(__import__("sys").modules, "rawpy",
                        type("rawpy", (), {"imread": staticmethod(lambda path: FakeRaw())}))
    target = tmp_path / "out.dng"
    record = dng_transcode.copy_for_darktable(source, target)
    assert record["linearization_table_kept"] is True
    with tifffile.TiffFile(target) as tif:
        page = tif.pages[0]
        assert page.compression == 1 and page.bitspersample == 16
        assert np.array_equal(page.tags[50712].value, table)
        raw = np.frombuffer(target.read_bytes(), "<u2", count=16 * 16 * 3,
                            offset=page.dataoffsets[0]).reshape(16, 16, 3)[:6, :8]
        assert np.array_equal(table[raw], table[codes])
    with tifffile.TiffFile(source) as tif:
        assert tif.pages[0].compression == 7  # the original is never modified
    assert target.stat().st_size > source.stat().st_size


def test_non_dng_is_a_plain_copy(tmp_path):
    source = tmp_path / "a.ARW"
    source.write_bytes(b"raw bytes")
    assert dng_transcode.copy_for_darktable(source, tmp_path / "b.ARW") is None
    assert (tmp_path / "b.ARW").read_bytes() == b"raw bytes"


def test_inconsistent_libraw_shape_is_refused(tmp_path, monkeypatch):
    source = tmp_path / "in.dng"
    _linear_dng(source, 7)

    class Wrong:
        raw_image_visible = np.zeros((2, 2, 3), np.uint16)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(__import__("sys").modules, "rawpy",
                        type("rawpy", (), {"imread": staticmethod(lambda path: Wrong())}))
    with pytest.raises(ValueError, match="LibRaw returned"):
        dng_transcode.copy_for_darktable(source, tmp_path / "out.dng")
