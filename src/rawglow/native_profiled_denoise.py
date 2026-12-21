"""Darktable 5.6.2 profiled wavelets for high-ISO native look jobs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

from rawglow.core.camera_noise_profile import (
    denoiseprofile_v12_parameters,
    exact_camera_noise_profile,
)

from .export_evidence import inspect_cpu_export_log
from .noise_profile import inspect_noise_profile

ISO_MIN = 1600
POLICY = "darktable-5.6.2-profiled-wavelets-high-iso-v1"
OPERATION = "denoiseprofile"
VERSION = 12


def catalog_path(binary, install):
    if install is not None:
        return Path(install["tree"]["path"]) / "usr/share/darktable/noiseprofiles.json"
    prefix = Path(binary).resolve().parent.parent
    for folder in ("share/darktable", "Resources/share/darktable"):
        candidate = prefix / folder / "noiseprofiles.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Darktable's installed noiseprofiles.json is required for high ISO")


def read_catalog(path):
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def high_iso(metadata):
    """The RAW's ISO when it needs profiled denoise, None below the threshold.

    An unreadable ISO is an error: silently treating it as low ISO would
    export a high-ISO photograph without denoise.
    """
    iso = metadata.get("iso")
    if isinstance(iso, bool) or not isinstance(iso, (int, float)) or not math.isfinite(iso) or iso < 1:
        raise ValueError(f"RAW ISO is missing or invalid ({iso!r}); profiled denoise cannot be decided")
    if iso < ISO_MIN:
        return None
    return int(iso)


def _profile(catalog, make, model, iso):
    available = inspect_noise_profile(catalog, make=make, model=model, iso=iso)["available_isos"]

    def exact(value):
        return exact_camera_noise_profile(catalog, maker=make, model=model, iso=value)["profile"]

    if iso in available:
        return "exact", exact(iso)
    lower = max((value for value in available if value < iso), default=None)
    upper = min((value for value in available if value > iso), default=None)
    if lower is not None and upper is not None:
        left, right = exact(lower), exact(upper)
        fraction = (iso - lower) / (upper - lower)
        profile = {key: [a + fraction * (b - a) for a, b in zip(left[key], right[key])]
                   for key in ("a", "b")}
        return "interpolated", {"name": f"ISO {lower:g}–{upper:g}", "iso": iso, **profile}
    return "generic_poissonian", {"name": "generic poissonian", "iso": iso,
                                  "a": [0.0001] * 3, "b": [0.] * 3}


def plan(metadata, iso, catalog, catalog_sha):
    """Return the identity record and the exact native module bytes."""
    import numpy as np

    make, model = (metadata.get(key) or "unknown" for key in ("make", "model"))
    mode, profile = _profile(catalog, make, model, iso)
    blob = bytearray(denoiseprofile_v12_parameters(
        {"state": "matched", "requested": {"maker": make, "model": model, "iso": iso}, "profile": profile},
        strength=1., luminance=.5, chroma=.5))
    a = np.float32(profile["a"][1])
    log_a = float(np.log(a))
    radius = min(int(np.float32(1) + a * np.float32(15000) + a * a * np.float32(300000)), 8)
    shadows = min(max(float(np.float32(.1)) - .1 * log_a, .7), 1.8)
    bias = -max(5 + .5 * log_a, 0.)
    scattering = min(float(a * np.float32(3000)), 1.)
    struct.pack_into("<6f", blob, 0, radius, 7., 1., shadows, bias, scattering)
    if mode != "generic_poissonian":
        struct.pack_into("<f", blob, 32, -1.)
    controls = dict(zip(("radius", "neighbourhood", "strength", "shadows", "bias", "scattering",
                         "central_pixel_weight", "overshooting"), struct.unpack_from("<8f", blob)))
    return {"policy": POLICY, "iso": iso, "iso_min": ISO_MIN, "make": make, "model": model,
            "profile_kind": mode, "camera_profile": profile, "catalog_sha256": catalog_sha,
            "module": VERSION, "mode": "wavelets_y0u0v0", "curve_node_strength": .5,
            "controls": controls, "parameters_sha256": hashlib.sha256(blob).hexdigest()}, bytes(blob)


def insert_history(library, blob):
    """Enable the pinned module only in the one-source private lens library."""
    if len(blob) != 416:
        raise ValueError("darktable denoiseprofile v12 expects 416 bytes")
    with closing(sqlite3.connect(Path(library).resolve(strict=True))) as db, db:  # closed: Windows locks open files
        (image, next_num), = db.execute("SELECT id, history_end FROM images").fetchall()
        rows = db.execute("SELECT num, operation FROM history WHERE imgid=? ORDER BY num", (image,)).fetchall()
        if [num for num, _ in rows] != list(range(next_num)) or any(op == OPERATION for _, op in rows):
            raise ValueError("unexpected private denoise history")
        (blend, version), = db.execute(
            "SELECT blendop_params, blendop_version FROM history "
            "WHERE imgid=? AND operation='exposure' AND enabled=1 AND multi_priority=0", (image,)).fetchall()
        if version != 14 or len(blend) != 420 or struct.unpack_from("<i", blend)[0] != 0:
            raise ValueError("expected the default unmasked blend format")
        db.execute("INSERT INTO history (imgid,num,module,operation,op_params,enabled,"
                   "blendop_params,blendop_version,multi_priority,multi_name,multi_name_hand_edited) "
                   "VALUES (?,?,?,?,?,1,?,?,0,'',0)", (image, next_num, VERSION, OPERATION, blob, blend, version))
        db.execute("UPDATE images SET history_end=? WHERE id=?", (next_num + 1, image))


def verify_export(log):
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    evidence = inspect_cpu_export_log(clean)
    order = evidence["processed_modules"]
    stages = ("demosaic", OPERATION, "colorin")
    loaded = re.search(r"\[history\] successfully loaded module denoiseprofile from history\s+"
                       r"blendop v\. 14:\s*version ok\s*params ok\s+"
                       r"params v\. 12:\s*version ok\s*params ok", clean)
    if (not loaded or any(order.count(op) != 1 for op in stages)
            or sorted(stages, key=order.index) != list(stages)):
        raise ValueError("darktable profiled denoise v12 CPU execution could not be verified")
    return {"status": "verified_cpu_export", "processed_modules": order}
