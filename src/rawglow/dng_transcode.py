"""Lossless rewrite of DNGs whose raw data darktable's decoder cannot read.

Apple ProRAW stores LinearRaw pixels as lossless JPEG with predictor 7, which
rawspeed (darktable 5.6.2) rejects ("Unsupported predictor mode: 7"). LibRaw
decodes it, so the private working copy gets the same tiles uncompressed:
every tag (colour matrices, gain maps, EXIF) stays byte-identical, only the
raw tiles are appended uncompressed and the tile offsets, byte counts,
Compression and BitsPerSample entries are patched in place. LibRaw returns
values after the LinearizationTable; they are mapped back to table indices
and checked to round-trip exactly, so darktable applies the same table.
"""

from __future__ import annotations

import shutil
import struct
from pathlib import Path

LINEAR_RAW = 34892
LOSSLESS_JPEG = 7
LINEARIZATION_TABLE = 50712


def _linear_raw_jpeg(path: Path):
    """The tiled LinearRaw lossless-JPEG IFD of a DNG, or None."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            for page in tif.pages:
                for sub in [page, *(page.pages or [])]:
                    tags = sub.tags
                    if (tags.valueof(262) == LINEAR_RAW and tags.valueof(259) == LOSSLESS_JPEG
                            and 324 in tags and 325 in tags):
                        return {
                            'byteorder': tif.byteorder,
                            'shape': (sub.imagelength, sub.imagewidth, sub.samplesperpixel),
                            'tile': (tags.valueof(323), tags.valueof(322)),
                            'tags': {code: (tags[code].dtype, tags[code].count, tags[code].valueoffset)
                                     for code in (258, 259, 324, 325)},
                            'table': tags.valueof(LINEARIZATION_TABLE),
                        }
    except (tifffile.TiffFileError, OSError, ValueError):
        return None
    return None


def needs_transcode(path) -> bool:
    path = Path(path)
    return path.suffix.lower() == '.dng' and _linear_raw_jpeg(path) is not None


def copy_for_darktable(source, target) -> dict | None:
    """Copy ``source`` to ``target``; rewrite LinearRaw lossless JPEG uncompressed.

    Returns None for a plain copy, or a small audit record when rewritten.
    """
    import numpy as np

    source, target = Path(source), Path(target)
    shutil.copyfile(source, target)
    if source.suffix.lower() != '.dng':
        return None
    info = _linear_raw_jpeg(target)
    if info is None:
        return None
    import rawpy

    height, width, samples = info['shape']
    with rawpy.imread(str(target)) as raw:
        values = np.array(raw.raw_image_visible)
    if values.ndim != 3 or values.shape[:2] != (height, width) or values.shape[2] < samples:
        raise ValueError(f'LibRaw returned {values.shape} for a {info["shape"]} LinearRaw DNG')
    values = values[..., :samples].astype(np.uint16)
    table = info['table']
    if table is not None:
        table = np.asarray(table, dtype=np.uint16)
        if np.any(np.diff(table.astype(np.int64)) < 0):
            raise ValueError('LinearizationTable is not monotonic; cannot invert it exactly')
        codes = np.minimum(np.searchsorted(table, values, side='left'), len(table) - 1).astype(np.uint16)
        if not np.array_equal(table[codes], values):
            raise ValueError('decoded values do not round-trip through the LinearizationTable')
        values = codes

    tile_h, tile_w = info['tile']
    rows, cols = -(-height // tile_h), -(-width // tile_w)
    padded = np.zeros((rows * tile_h, cols * tile_w, samples), np.uint16)
    padded[:height, :width] = values
    order = '<' if info['byteorder'] == '<' else '>'
    dtype = np.dtype(order + 'u2')
    tiles = rows * cols
    tags = info['tags']
    if tags[324][1] != tiles or tags[325][1] != tiles or tags[258][1] != samples:
        raise ValueError('tile layout does not match the IFD counts')

    with open(target, 'r+b') as handle:
        handle.seek(0, 2)
        offsets, counts = [], []
        for row in range(rows):
            for col in range(cols):
                if handle.tell() % 2:
                    handle.write(b'\0')
                block = padded[row*tile_h:(row+1)*tile_h, col*tile_w:(col+1)*tile_w].astype(dtype)
                offsets.append(handle.tell())
                counts.append(block.nbytes)
                handle.write(block.tobytes())
        if handle.tell() > 0xffffffff:
            raise ValueError('rewritten DNG exceeds the 4 GiB TIFF offset range')

        def patch(code, values):
            kind, count, offset = tags[code]
            fmt = {3: 'H', 4: 'I'}.get(kind)
            if fmt is None or count != len(values):
                raise ValueError(f'unexpected TIFF type {kind} for tag {code}')
            handle.seek(offset)
            handle.write(struct.pack(order + fmt * count, *values))

        patch(324, offsets)
        patch(325, counts)
        patch(259, [1])
        patch(258, [16] * samples)
    return {'reason': 'LinearRaw lossless JPEG not decodable by darktable',
            'method': 'LibRaw decode, uncompressed 16-bit tiles, all tags kept',
            'linearization_table_kept': table is not None}
