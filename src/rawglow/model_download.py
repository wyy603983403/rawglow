"""Download the look lane's models from their upstream sources and verify every byte.

Each file is streamed to a private temporary file next to its destination,
hashed, and only then renamed into place. A file that is already present is
kept if its SHA-256 matches and refused (never overwritten) if it does not.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from . import oneformer
from .faces import YUNET_NAME, YUNET_URL
from .matte import MODNET_NAME, MODNET_SHA256, MODNET_SOURCES
from .ops.detect_face_regions import MODEL_SHA256 as YUNET_SHA256

_HF = "https://huggingface.co"
MAX_BYTES = 1 << 30


class ModelDownloadError(RuntimeError):
    """A model could not be fetched or did not match its pinned SHA-256."""


def plan(*, scene: bool = True) -> list[dict]:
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
    return items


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


def download_models(root: Path, *, scene: bool = True, opener=urllib.request.urlopen,
                    emit=print) -> dict:
    """Fetch every missing model file into ``root``; verify the ones already there."""
    report = {}
    for item in plan(scene=scene):
        report[item["path"]] = status = fetch(item, root, opener=opener)
        emit(f"[{status}] {item['path']}")
    return report
