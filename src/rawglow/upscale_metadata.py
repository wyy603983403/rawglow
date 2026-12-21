"""Carry native look metadata to x2 without copying native TIFF dimensions.

Only the explicit EXIF/XMP pixel-dimension fields change. Unknown Darktable XMP
is preserved as XML, then written as a complete binary packet and read back.
The original look_lane module and its native-size rules are untouched.
"""

from __future__ import annotations

import hashlib
import subprocess
import uuid
from pathlib import Path
from xml.dom import Node, minidom

from .colab_jobs import file_record

_EXIF = "http://ns.adobe.com/exif/1.0/"
_TIFF = "http://ns.adobe.com/tiff/1.0/"
_DIMENSIONS = {(_EXIF, "PixelXDimension"): 0, (_EXIF, "PixelYDimension"): 1,
               (_TIFF, "ImageWidth"): 0, (_TIFF, "ImageLength"): 1}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _semantic(node):
    if node.nodeType == Node.ELEMENT_NODE:
        attributes = []
        for i in range(node.attributes.length):
            attr = node.attributes.item(i)
            value = "<pixel-dimension>" if (attr.namespaceURI, attr.localName) in _DIMENSIONS else attr.value
            attributes.append((attr.namespaceURI, attr.name, value))
        children = (("<pixel-dimension>",) if (node.namespaceURI, node.localName) in _DIMENSIONS else
                    tuple(_semantic(child) for child in node.childNodes))
        return node.nodeType, node.namespaceURI, node.nodeName, tuple(sorted(attributes, key=str)), children
    if node.nodeType == Node.DOCUMENT_NODE:
        return node.nodeType, tuple(_semantic(child) for child in node.childNodes)
    return node.nodeType, node.nodeName, node.nodeValue


def rewrite_xmp_dimensions(packet: bytes, width: int, height: int):
    """Namespace-aware geometry-only rewrite, preserving unrecognised XML content."""
    _require(type(packet) is bytes and len(packet) <= 16 * 1024**2, "bounded binary XMP packet required")
    if not packet:
        return packet, []
    _require(b"<!DOCTYPE" not in packet.upper() and b"<!ENTITY" not in packet.upper(),
             "XMP document types/entities are not admitted")
    document = minidom.parseString(packet)
    before = _semantic(document)
    dimensions, changed = (width, height), []
    for node in document.getElementsByTagName("*"):
        for i in range(node.attributes.length):
            attr = node.attributes.item(i)
            key = attr.namespaceURI, attr.localName
            if key in _DIMENSIONS:
                value = str(dimensions[_DIMENSIONS[key]])
                if attr.value != value:
                    changed.append({"namespace": key[0], "field": key[1], "old": attr.value, "new": value})
                    attr.value = value
        key = node.namespaceURI, node.localName
        if key in _DIMENSIONS:
            _require(all(child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE) for child in node.childNodes),
                     "XMP pixel dimensions must be scalar values")
            old = "".join(child.nodeValue for child in node.childNodes)
            value = str(dimensions[_DIMENSIONS[key]])
            if old != value:
                changed.append({"namespace": key[0], "field": key[1], "old": old, "new": value})
                for child in list(node.childNodes):
                    node.removeChild(child)
                node.appendChild(document.createTextNode(value))
    _require(_semantic(document) == before, "XMP rewrite changed a non-geometry field")
    # ExifTool's binary-XMP validator requires xpacket/xmpmeta first. A Document
    # serializer introduces an XML declaration that it rejects despite exit 0.
    result = b"".join(child.toxml(encoding="utf-8") for child in document.childNodes) if changed else packet
    _require(_semantic(minidom.parseString(result)) == before, "XMP serialization changed non-geometry content")
    return result, changed


def _pixels(path, icc):
    import numpy as np
    import tifffile

    with tifffile.TiffFile(path) as image:
        _require(len(image.pages) == 1, "single-page RGB16 TIFF required")
        page = image.pages[0]
        tag = page.tags.get(34675)
        _require(page.dtype == np.dtype("uint16") and page.photometric == 2 and page.planarconfig == 1 and
                 len(page.shape) == 3 and page.shape[2] == 3 and tag is not None and bytes(tag.value) == icc,
                 "x2 metadata source/output must retain RGB16 and the original ICC")
        pixels = np.ascontiguousarray(page.asarray())
        return tuple(page.shape), hashlib.sha256(memoryview(pixels).cast("B")).hexdigest()


def carry_upscaled_metadata(tool, source: Path, target: Path, icc: bytes):
    from .look_lane import (
        APEX_REL_TOLERANCE,
        APEX_TAGS,
        FLOAT_REL_TOLERANCE,
        RAW_ONLY_TAGS,
        STRUCTURAL_TAGS,
        _same,
    )

    source, target = Path(source), Path(target)
    original = file_record(source)
    source_shape, _ = _pixels(source, icc)
    before = _pixels(target, icc)
    height, width = source_shape[:2]
    _require(before[0] == (height * 2, width * 2, 3), "derived TIFF must have twice the native dimensions")
    binary = getattr(tool, "binary", None)
    _require(isinstance(binary, str) and binary, "ExifTool binary is required for x2 metadata")
    packet, changes = rewrite_xmp_dimensions(tool.xmp_packet(source), width * 2, height * 2)
    common = [binary, "-q", "-m", "-overwrite_original"]
    # Never copy structural TIFF tags from the native-size source into the x2 file.
    subprocess.run([*common, "-TagsFromFile", str(source), "-all:all", "-unsafe", "--icc_profile:all",
                    *("--" + name for name in sorted(STRUCTURAL_TAGS)), str(target)],
                   check=True, capture_output=True)
    dimensions = [f"-ExifIFD:ExifImageWidth={width * 2}", f"-ExifIFD:ExifImageHeight={height * 2}"]
    if packet:
        scratch = target.parent / (".x2-xmp-" + uuid.uuid4().hex + ".xmp")
        with scratch.open("xb") as stream:
            stream.write(packet)
        # ExifTool -TAG<=DATFILE writes the entire binary packet, including unknown namespaces.
        dimensions.append("-XMP<=" + str(scratch))
    subprocess.run([*common, *dimensions, str(target)], check=True, capture_output=True)
    _require(_pixels(target, icc) == before, "metadata copy changed x2 pixels, shape or ICC")
    _require(tool.xmp_packet(target) == packet, "x2 XMP packet did not read back exactly")
    old, new = tool.read(source), tool.read(target)
    _require(new.get("ExifIFD:ExifImageWidth") == width * 2 and
             new.get("ExifIFD:ExifImageHeight") == height * 2, "derived EXIF dimensions are incorrect")
    geometry = {"ExifImageWidth", "ExifImageHeight"}
    compared = {k: v for k, v in old.items() if k.split(":", 1)[-1] not in STRUCTURAL_TAGS | RAW_ONLY_TAGS | geometry}
    mismatched = [k for k, value in compared.items() if not _same(value, new.get(k),
                  APEX_REL_TOLERANCE if k.split(":", 1)[-1] in APEX_TAGS else FLOAT_REL_TOLERANCE)]
    _require(not mismatched, "x2 metadata fields were not carried: " + ", ".join(mismatched[:8]))
    _require(file_record(source) == original, "native master changed while carrying x2 metadata")
    return {"tool": "exiftool", "tags_compared": len(compared), "tags_matched": len(compared),
            "xmp_geometry_changes": changes, "xmp_packet_only_geometry_changed": True,
            "native_master_unchanged": True, "pixels_and_ICC_unchanged": True,
            "pixel_dimensions": [width * 2, height * 2],
            "not_carried_raw_only": sorted(k for k in old if k.split(":", 1)[-1] in RAW_ONLY_TAGS)}
