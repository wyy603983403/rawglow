"""Pinned Darktable 5.6.2 AppImage install for the Colab native baseline.

The expected SHA256 values below were checked on 2026-11-22 against the
official GitHub release page ``release-5.6.2`` (release-notes checksum list
and GitHub's per-asset digest, which agreed). Fresh downloads of both official
assets matched: x86_64 178346488 bytes and aarch64 171637256 bytes. Those checks
establish the downloaded bytes, not a runtime or photographic quality approval.
Every install still requires a streamed download to hash to the pinned value.
A wrong transcription fails closed; it cannot admit an unverified binary.

Nothing is executed before its hash is verified. Extraction uses the
AppImage's own ``--appimage-extract`` (no FUSE needed); the upstream AppRun
selects ``usr/bin/darktable-cli`` only when ``$APPIMAGE`` is set, so a small
wrapper sets it explicitly instead of relying on argv[0] symlinks.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import tempfile
import urllib.request
from pathlib import Path

DARKTABLE_VERSION = "5.6.2"
RELEASE = {
    "version": DARKTABLE_VERSION,
    "tag": "release-5.6.2",
    # Official Git tag/ref API, independently checked on 2026-11-22.
    "tag_object": "908607e556359a4167a63515a3ee7a8393ba7284",
    "tag_commit": "20891f6c6fa7be995e5bf9dff9d1ee5062051773",
    "release_page": "https://github.com/darktable-org/darktable/releases/tag/release-5.6.2",
}
_BASE = "https://github.com/darktable-org/darktable/releases/download/release-5.6.2/"
# Official .github/workflows/nightly.yml AppImage compatibility notice.
ASSETS = {
    "x86_64": {"name": "Darktable-5.6.2-x86_64.AppImage",
               "sha256": "4b0d1c737a2a18c7d8afb81aa3daaf25930bbe541dda98e6354dabd5c2e4dc36",
               "min_glibc": [2, 35]},
    "aarch64": {"name": "Darktable-5.6.2-aarch64.AppImage",
                "sha256": "5b8015f8534453cb3bbd6e5a03e362cb7d9d9573f20d3928aadad354df18ad10",
                "min_glibc": [2, 39]},
}
for _asset in ASSETS.values():
    _asset["url"] = _BASE + _asset["name"]
PROVENANCE = ("expected digest checked against the official GitHub release page on "
              "2026-11-22; release-notes list and GitHub asset digest agreed; both "
              "x86_64 and aarch64 confirmed against fresh downloaded bytes that day "
              "(hash verification, not runtime or quality approval); "
              "every install still re-verifies the downloaded bytes")
MAX_ASSET_BYTES = 400 * 1024 * 1024
RECORD_NAME = "install.json"


class FrontendInstallError(RuntimeError):
    """Raised when the pinned frontend cannot be proven to be the expected asset."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_sha256(path: Path) -> str:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FrontendInstallError(f"ordinary file required: {path.name}")
    return _sha256(path)


def select_asset(machine: str | None = None, libc: tuple | None = None) -> dict:
    """Pick the official AppImage for this machine; refuse unsupported hosts."""
    machine = (machine or platform.machine()).lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if machine not in ASSETS:
        raise FrontendInstallError(f"no official Darktable {DARKTABLE_VERSION} AppImage for {machine}")
    name, version = libc if libc is not None else platform.libc_ver()
    if name != "glibc":
        raise FrontendInstallError("official AppImage requires glibc")
    try:
        actual = [int(part) for part in str(version).split(".")[:2]]
    except ValueError as exc:
        raise FrontendInstallError(f"unreadable glibc version {version!r}") from exc
    asset = dict(ASSETS[machine], machine=machine)
    if len(actual) != 2 or actual < asset["min_glibc"]:
        raise FrontendInstallError(
            f"glibc {version} is older than the required {asset['min_glibc'][0]}."
            f"{asset['min_glibc'][1]}")
    asset["glibc"] = ".".join(map(str, actual))
    return asset


def download_verified(asset: dict, directory: Path, *, opener=urllib.request.urlopen) -> Path:
    """Stream to a private temp file, hash, then publish; never overwrite a mismatch."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / asset["name"]
    if target.is_symlink():
        raise FrontendInstallError("AppImage path must not be a symlink")
    if target.exists():
        if _regular_sha256(target) != asset["sha256"]:
            raise FrontendInstallError("existing AppImage differs from the pinned SHA256; "
                                       "not overwriting it")
        target.chmod(0o700)
        return target
    digest, size = hashlib.sha256(), 0
    descriptor, temporary = tempfile.mkstemp(prefix=".download-", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as handle, opener(asset["url"], timeout=120) as response:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > MAX_ASSET_BYTES:
                    raise FrontendInstallError("download exceeds the expected asset size bound")
                digest.update(chunk)
                handle.write(chunk)
        if digest.hexdigest() != asset["sha256"]:
            raise FrontendInstallError("downloaded AppImage SHA256 does not match the pinned value")
        os.chmod(temporary, 0o700)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def tree_digest(root: Path, *, content: bool = True) -> str:
    """Digest every entry without following links.

    ``content=True`` hashes file bytes (install time). ``content=False`` is the
    cheap per-image recheck of names, types, modes, sizes and mtimes.
    """
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            entry = ["link", relative, os.readlink(path)]
        elif stat.S_ISDIR(info.st_mode):
            entry = ["dir", relative]
        elif stat.S_ISREG(info.st_mode):
            mode = stat.S_IMODE(info.st_mode) & 0o111
            entry = ["file", relative, mode, info.st_size,
                     _sha256(path) if content else info.st_mtime_ns]
        else:
            raise FrontendInstallError(f"unexpected special file in AppImage tree: {relative}")
        digest.update(json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _write_wrapper(path: Path, apprun: Path, appimage: Path) -> None:
    script = ("#!/bin/sh\n"
              "# Generated by rawglow.frontend_install; selects darktable-cli\n"
              "# inside the hash-verified extracted AppImage.\n"
              f"APPIMAGE={shlex.quote(str(appimage))} exec {shlex.quote(str(apprun))} "
              "darktable-cli \"$@\"\n")
    path.write_text(script, encoding="utf-8")
    path.chmod(0o700)


def install_darktable(root: Path, *, asset: dict | None = None,
                      opener=urllib.request.urlopen, runner=subprocess.run) -> tuple[Path, dict]:
    """Return ``(darktable-cli wrapper, install record)`` for the pinned AppImage."""
    root = Path(root)
    asset = asset or select_asset()
    appimage = download_verified(asset, root / "assets", opener=opener)
    install_dir = root / f"darktable-{DARKTABLE_VERSION}-{asset['sha256'][:16]}"
    if install_dir.exists():
        record = json.loads((install_dir / RECORD_NAME).read_text(encoding="utf-8"))
        verify_install(record, full=True)
        return Path(record["wrapper"]["path"]), record
    # Verify again immediately before executing the asset.
    if _regular_sha256(appimage) != asset["sha256"]:
        raise FrontendInstallError("AppImage changed after download verification")
    staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=root))
    try:
        runner([str(appimage), "--appimage-extract"], cwd=staging, check=True,
               capture_output=True, text=True)
        extracted = staging / "squashfs-root"
        apprun, cli = extracted / "AppRun", extracted / "usr" / "bin" / "darktable-cli"
        for required in (apprun, cli):
            _regular_sha256(required)
        if _regular_sha256(appimage) != asset["sha256"]:
            raise FrontendInstallError("AppImage changed during extraction")
        final = install_dir / "squashfs-root"
        install_dir.mkdir()
        try:
            extracted.rename(final)
            wrapper = install_dir / "darktable-cli"
            _write_wrapper(wrapper, final / "AppRun", appimage)
            record = {
                "schema_version": 1, "release": dict(RELEASE),
                "asset": {key: asset[key] for key in ("name", "url", "sha256", "machine",
                                                       "min_glibc", "glibc")},
                "asset_provenance": PROVENANCE,
                "appimage": {"path": str(appimage), "sha256": _regular_sha256(appimage)},
                "tree": {"path": str(final), "content_sha256": tree_digest(final),
                         "stat_sha256": tree_digest(final, content=False)},
                "darktable_cli_sha256": _regular_sha256(final / "usr" / "bin" / "darktable-cli"),
                "apprun_sha256": _regular_sha256(final / "AppRun"),
                "wrapper": {"path": str(wrapper), "sha256": _regular_sha256(wrapper)},
                "colab_runtime_verified": False,
            }
            (install_dir / RECORD_NAME).write_text(
                json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        except BaseException:
            shutil.rmtree(install_dir, ignore_errors=True)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return wrapper, record


def verify_install(record: dict, *, full: bool = False) -> None:
    """Fail if the asset, extracted tree, launcher or wrapper drifted."""
    if record.get("schema_version") != 1 or record.get("release") != RELEASE:
        raise FrontendInstallError("install record is not for the pinned release")
    expected = ASSETS.get(record["asset"]["machine"], {}).get("sha256")
    if record["asset"]["sha256"] != expected or record["appimage"]["sha256"] != expected:
        raise FrontendInstallError("install record asset digest is not the pinned digest")
    if _regular_sha256(Path(record["appimage"]["path"])) != expected:
        raise FrontendInstallError("AppImage bytes changed")
    tree = Path(record["tree"]["path"])
    if tree_digest(tree, content=False) != record["tree"]["stat_sha256"]:
        raise FrontendInstallError("extracted Darktable tree changed")
    if full and tree_digest(tree) != record["tree"]["content_sha256"]:
        raise FrontendInstallError("extracted Darktable tree content changed")
    checks = ((tree / "usr" / "bin" / "darktable-cli", record["darktable_cli_sha256"]),
              (tree / "AppRun", record["apprun_sha256"]),
              (Path(record["wrapper"]["path"]), record["wrapper"]["sha256"]))
    for path, digest in checks:
        if _regular_sha256(path) != digest:
            raise FrontendInstallError(f"{path.name} changed")


def identity(record: dict) -> dict:
    """Location-independent part of an install record for the job identity."""
    return {"release": record["release"], "asset": record["asset"],
            "tree_content_sha256": record["tree"]["content_sha256"],
            "darktable_cli_sha256": record["darktable_cli_sha256"],
            "apprun_sha256": record["apprun_sha256"]}
