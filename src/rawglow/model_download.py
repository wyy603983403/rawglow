"""Download the look lane's models from their upstream sources and verify every byte.

Each file is streamed to a private temporary file next to its destination,
hashed, and only then renamed into place. A file that is already present is
kept if its SHA-256 matches and refused (never overwritten) if it does not.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from . import oneformer, portrait_models
from .faces import YUNET_NAME, YUNET_URL
from .matte import MODNET_NAME, MODNET_SHA256, MODNET_SOURCES
from .ops.detect_face_regions import MODEL_SHA256 as YUNET_SHA256

_HF = "https://huggingface.co"
MAX_BYTES = 2 << 30
SEGFACE_GIT = "https://github.com/Kartik-3004/SegFace.git"
SEGFACE_WEIGHTS_REVISION = "7c6077ee6b09c0ea63ac15c5b4184db52637da78"
AGE_MODEL = "dima806/facial_age_image_detection"


class ModelDownloadError(RuntimeError):
    """A model could not be fetched or did not match its pinned SHA-256."""


def plan(*, scene: bool = True, portrait: bool = True) -> list[dict]:
    """Files to fetch, as relative path, URL and expected SHA-256."""
    items = [
        {"path": YUNET_NAME, "url": YUNET_URL, "sha256": YUNET_SHA256},
        {"path": MODNET_NAME, "url": MODNET_SOURCES[1], "sha256": MODNET_SHA256},
    ]
    if scene:
        for name, digest in oneformer.FILES.items():
            if name == oneformer.CLASSES:
                url = (f"{_HF}/datasets/shi-labs/oneformer_demo/resolve/"
                       f"{oneformer.CLASS_REVISION}/{name}")
            else:
                url = f"{_HF}/{oneformer.MODEL}/resolve/{oneformer.REVISION}/{name}"
            items.append({"path": f"{oneformer.DIRECTORY}/{name}", "url": url, "sha256": digest})
    if portrait:
        for name, digest in portrait_models.FILES.items():
            if name.startswith("age/"):
                url = (f"{_HF}/{AGE_MODEL}/resolve/{portrait_models.AGE_REV}/"
                       f"{name.removeprefix('age/')}")
            else:
                url = (f"{_HF}/kartiknarayan/SegFace/resolve/{SEGFACE_WEIGHTS_REVISION}/"
                       f"convnext_celeba_512/{name}")
            items.append({"path": name, "url": url, "sha256": digest})
    return items


def fetch_segface_source(root: Path, *, runner=subprocess.run) -> str:
    """Clone the official SegFace code at the pinned commit (needed to build the network)."""
    target = Path(root) / "SegFace"

    def git(*args, cwd=target):
        return runner(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                      text=True).stdout.strip()

    if target.exists():
        if (git("rev-parse", "HEAD") != portrait_models.SEGFACE_REV
                or git("status", "--porcelain")):
            raise ModelDownloadError("SegFace exists but is not the clean pinned checkout")
        return "present"
    target.parent.mkdir(parents=True, exist_ok=True)
    runner(["git", "clone", "--quiet", SEGFACE_GIT, str(target)], check=True,
           capture_output=True, text=True)
    git("checkout", "--quiet", portrait_models.SEGFACE_REV)
    return "downloaded"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(item: dict, root: Path, *, opener=urllib.request.urlopen) -> str:
    """Fetch one file; returns "present" or "downloaded"."""
    target = Path(root) / item["path"]
    if target.is_symlink():
        raise ModelDownloadError(f"{item['path']} must not be a symlink")
    if target.exists():
        if _sha256(target) != item["sha256"]:
            raise ModelDownloadError(
                f"{item['path']} exists but its SHA-256 differs; not overwriting it")
        return "present"
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    descriptor, temporary = tempfile.mkstemp(prefix=".download-", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle, opener(item["url"], timeout=120) as response:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ModelDownloadError(f"{item['path']} is larger than expected")
                digest.update(chunk)
                handle.write(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ModelDownloadError(f"{item['path']} SHA-256 mismatch from {item['url']}")
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return "downloaded"


def download_models(root: Path, *, scene: bool = True, portrait: bool = True,
                    opener=urllib.request.urlopen, runner=subprocess.run, emit=print) -> dict:
    """Fetch every missing model file into ``root``; verify the ones already there."""
    report = {}
    if portrait:
        report["SegFace"] = status = fetch_segface_source(root, runner=runner)
        emit(f"[{status}] SegFace (source at {portrait_models.SEGFACE_REV[:12]})")
    for item in plan(scene=scene, portrait=portrait):
        report[item["path"]] = status = fetch(item, root, opener=opener)
        emit(f"[{status}] {item['path']}")
    return report
