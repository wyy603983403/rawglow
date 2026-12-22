"""Glue between the native Darktable development and the finishing look.

Everything here is about producing the look master honestly: a camera-JPEG
reference read from the RAW, a 16-bit sRGB TIFF written with the working ICC,
and EXIF/XMP carried over from Darktable's TIFF with exiftool, then verified
tag by tag with the pixels re-read unchanged. No step here judges quality.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

# TIFF structure tags that legitimately differ between Darktable's file and ours.
STRUCTURAL_TAGS = {
    "StripOffsets", "StripByteCounts", "RowsPerStrip", "Compression", "Predictor",
    "TileWidth", "TileLength", "TileOffsets", "TileByteCounts", "SubfileType",
    "ImageWidth", "ImageHeight", "BitsPerSample", "SamplesPerPixel",
    "PhotometricInterpretation", "PlanarConfiguration", "SampleFormat",
    "MinSampleValue", "MaxSampleValue", "ExtraSamples",
}
# Sony RAW lens-correction tables that Darktable passes through into IFD0. They only
# mean something to a RAW developer, and exiftool cannot write them; they are listed
# as not carried in every image's record rather than silently dropped.
# Tags that describe the RAW data and that exiftool cannot write into a TIFF master:
# Sony lens-correction arrays and the DNG-only NoiseReductionApplied (Apple ProRAW).
RAW_ONLY_TAGS = {"ChromaticAberrationCorrParams", "DistortionCorrParams",
                 "VignettingCorrParams", "NoiseReductionApplied"}
FLOAT_REL_TOLERANCE = 1e-3  # rational re-encoding of ordinary float tags
# APEX-encoded tags (log2 scale) lose more precision when exiftool rewrites the rational:
# 1% of an f-number is under 1/70 stop, photographically irrelevant.
APEX_TAGS = {"MaxApertureValue", "ApertureValue", "ShutterSpeedValue", "BrightnessValue",
             "ExposureCompensation"}
APEX_REL_TOLERANCE = 1e-2


def camera_reference_median(raw_path):
    """Median linear luminance of the camera's embedded JPEG, or None if there is none."""
    import rawpy
    from PIL import Image

    from .look import reference_median_luminance

    try:
        with rawpy.imread(str(raw_path)) as raw:
            thumb = raw.extract_thumb()
    except (rawpy.LibRawError, OSError):
        return None
    if thumb.format == rawpy.ThumbFormat.JPEG:
        with Image.open(io.BytesIO(thumb.data)) as image:
            rgb = np.asarray(image.convert("RGB"))
    elif thumb.format == rawpy.ThumbFormat.BITMAP:
        rgb = np.asarray(thumb.data)
    else:
        return None
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size < 3 * 4096:
        return None
    return reference_median_luminance(rgb)


def write_master(path, rgb16, icc: bytes) -> None:
    import tifffile

    rgb16 = np.asarray(rgb16)
    if rgb16.dtype != np.uint16 or rgb16.ndim != 3 or rgb16.shape[2] != 3:
        raise ValueError("uint16 RGB master required")
    tifffile.imwrite(path, rgb16, photometric="rgb", planarconfig="contig",
                     compression="zlib", predictor=True, iccprofile=icc, metadata=None)


class ExifTool:
    """Copy EXIF/XMP/IPTC from Darktable's TIFF to the look master; read groups as JSON."""

    def __init__(self, binary: str | None = None):
        self.binary = binary or shutil.which("exiftool")
        if not self.binary:
            raise RuntimeError("exiftool is required to carry EXIF into the look master")

    def version(self) -> str:
        return subprocess.run([self.binary, "-ver"], check=True, capture_output=True,
                              text=True).stdout.strip()

    def copy(self, source, target) -> None:
        # -all:all keeps every tag in its original group; -unsafe includes InteropIFD and
        # similar. The XMP packet is then copied as one block, byte for byte, because
        # Darktable's own XMP namespace (its history) is not writable tag by tag.
        # -n copies raw values: print conversion would round f/2.828 to 2.8 and 1/23.8 s to 1/24.
        for tags in (["-all:all", "-unsafe", "--icc_profile:all"], ["-xmp"]):
            subprocess.run([self.binary, "-q", "-m", "-n", "-overwrite_original", "-TagsFromFile",
                            str(source), *tags, str(target)], check=True, capture_output=True)

    def xmp_packet(self, path) -> bytes:
        return subprocess.run([self.binary, "-b", "-xmp", str(path)], check=True,
                              capture_output=True).stdout

    def read(self, path) -> dict:
        out = subprocess.run([self.binary, "-j", "-n", "-G1", "-exif:all", "-xmp:all",
                              str(path)], check=True, capture_output=True, text=True).stdout
        records = json.loads(out)
        if len(records) != 1:
            raise ValueError("exiftool did not return exactly one record")
        return {k: v for k, v in records[0].items() if k != "SourceFile"}


def carry_metadata(tool, developed: Path, master: Path) -> dict:
    """Copy tags, then require every non-structural source tag to match and pixels unchanged."""
    import tifffile

    before = tifffile.imread(master)
    tool.copy(developed, master)
    after = tifffile.imread(master)
    if before.shape != after.shape or not np.array_equal(before, after):
        raise ValueError("metadata copy changed the master pixels")
    del before, after
    if tool.xmp_packet(developed) != tool.xmp_packet(master):
        raise ValueError("XMP packet not carried over byte for byte")
    source, target = tool.read(developed), tool.read(master)
    compared = {k: v for k, v in source.items()
                if k.split(":", 1)[-1] not in STRUCTURAL_TAGS | RAW_ONLY_TAGS}
    not_carried = sorted(k for k in source if k.split(":", 1)[-1] in RAW_ONLY_TAGS)
    mismatched = sorted(k for k, v in compared.items() if not _same(
        v, target.get(k), APEX_REL_TOLERANCE if k.split(":", 1)[-1] in APEX_TAGS
        else FLOAT_REL_TOLERANCE))
    if mismatched:
        raise ValueError("EXIF/XMP not carried over: " + ", ".join(
            f"{k} (source {source[k]!r}, master {target.get(k)!r})" for k in mismatched[:8]))
    rounded = sorted(k for k, v in compared.items() if v != target.get(k))
    return {"tool": "exiftool", "tags_compared": len(compared), "tags_matched": len(compared),
            "float_reencoded": rounded, "not_carried_raw_only": not_carried,
            "xmp_packet_identical": True,
            "has_exif": any(k.startswith(("IFD0:", "ExifIFD:")) for k in compared),
            "has_xmp": any(k.startswith("XMP") for k in compared)}


def _decimal(value):
    """exiftool -j prints long-precision numbers as strings ("0.00833046070813607")."""
    if isinstance(value, str) and any(c in value for c in ".eE"):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _same(a, b, tolerance: float = FLOAT_REL_TOLERANCE) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a == b:
        return True
    a, b = _decimal(a), _decimal(b)
    if (isinstance(a, float) or isinstance(b, float)) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
        return abs(a - b) <= tolerance * max(abs(a), abs(b))
    return False
