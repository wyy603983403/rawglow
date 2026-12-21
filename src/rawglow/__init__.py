"""RawGlow (拾光): automatic, non-destructive finishing of RAW photos."""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from pathlib import Path

_DISTRIBUTION_NAME = "rawglow"
_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


def _resolve_version() -> str:
    """Resolve the source-tree baseline, then installed distribution metadata."""

    version_file = Path(__file__).resolve().parents[2] / "VERSION"
    if version_file.is_file():
        value = version_file.read_text(encoding="utf-8").strip()
        if not _VERSION_PATTERN.fullmatch(value):
            raise RuntimeError(f"invalid VERSION value: {value!r}")
        return value

    try:
        return distribution_version(_DISTRIBUTION_NAME)
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "RawGlow version metadata is unavailable"
        ) from exc


__version__ = _resolve_version()

__all__ = ["__version__"]
