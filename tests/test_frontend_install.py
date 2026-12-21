"""Pinned Darktable AppImage install: verify-before-execute, drift and host gates.

The AppImage here is a synthetic shell script, not Darktable. Its AppRun mirrors
the binary-selection rule of upstream 5.6.2 ``packaging/AppImage/AppRun``
(``$1`` picks ``usr/bin/$1`` only when ``$APPIMAGE`` is set). No real asset is
downloaded or executed by these tests.
"""

import hashlib
import io
import json
import subprocess

import pytest

from rawglow import frontend_install as fi

import sys as _sys

pytestmark = pytest.mark.skipif(_sys.platform == "win32", reason="the pinned AppImage install is Linux-only; Windows uses darktable-cli.exe")

FAKE_APPIMAGE = b"""#!/bin/sh
[ "$1" = "--appimage-extract" ] || exit 64
mkdir -p squashfs-root/usr/bin
cat > squashfs-root/AppRun <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
if [ -n "$APPIMAGE" ] && [ -n "$1" ] && [ -e "$HERE/usr/bin/$1" ]; then
  EXECFILE="$HERE/usr/bin/$1"; shift
else
  EXECFILE="$HERE/usr/bin/darktable"
fi
exec "$EXECFILE" "$@"
EOF
printf '#!/bin/sh\\necho "this is darktable-cli 5.6.2 $*"\\n' > squashfs-root/usr/bin/darktable-cli
printf '#!/bin/sh\\necho "GUI darktable"\\n' > squashfs-root/usr/bin/darktable
ln -s darktable-cli squashfs-root/usr/bin/dt-link
chmod +x squashfs-root/AppRun squashfs-root/usr/bin/darktable-cli squashfs-root/usr/bin/darktable
"""


def _asset(payload=FAKE_APPIMAGE):
    return {"name": "Darktable-5.6.2-x86_64.AppImage", "url": "https://example.invalid/a",
            "sha256": hashlib.sha256(payload).hexdigest(), "machine": "x86_64",
            "min_glibc": [2, 35], "glibc": "2.35"}


def _opener(payload, calls=None):
    def opener(url, timeout):
        if calls is not None:
            calls.append(url)
        return io.BytesIO(payload)
    return opener


@pytest.fixture
def pinned(monkeypatch):
    asset = _asset()
    monkeypatch.setitem(fi.ASSETS, "x86_64", dict(fi.ASSETS["x86_64"], sha256=asset["sha256"]))
    return asset


def test_pinned_table_matches_official_release_metadata():
    # Official release-note checksums and GitHub asset digests, independently
    # matched to fresh downloads on 2026-11-22; these tests stay network-free.
    checksums = {
        "x86_64": "4b0d1c737a2a18c7d8afb81aa3daaf25930bbe541dda98e6354dabd5c2e4dc36",
        "aarch64": "5b8015f8534453cb3bbd6e5a03e362cb7d9d9573f20d3928aadad354df18ad10",
    }
    assert fi.DARKTABLE_VERSION == fi.RELEASE["version"] == "5.6.2"
    assert fi.RELEASE["tag_object"] == "908607e556359a4167a63515a3ee7a8393ba7284"
    assert fi.RELEASE["tag_commit"] == "20891f6c6fa7be995e5bf9dff9d1ee5062051773"
    assert set(fi.ASSETS) == set(checksums)
    for machine, asset in fi.ASSETS.items():
        assert asset["url"].startswith(
            "https://github.com/darktable-org/darktable/releases/download/release-5.6.2/")
        assert asset["name"] == f"Darktable-5.6.2-{machine}.AppImage"
        assert asset["sha256"] == checksums[machine]
    assert fi.ASSETS["x86_64"]["min_glibc"] == [2, 35]
    assert fi.ASSETS["aarch64"]["min_glibc"] == [2, 39]


@pytest.mark.parametrize("machine, libc, message", [
    ("riscv64", ("glibc", "2.39"), "no official"),
    ("x86_64", ("", ""), "requires glibc"),
    ("x86_64", ("glibc", "2.31"), "older than"),
    ("aarch64", ("glibc", "2.35"), "older than"),
])
def test_unsupported_hosts_are_refused(machine, libc, message):
    with pytest.raises(fi.FrontendInstallError, match=message):
        fi.select_asset(machine, libc)


def test_supported_host_selection():
    assert fi.select_asset("AMD64", ("glibc", "2.35"))["machine"] == "x86_64"
    assert fi.select_asset("arm64", ("glibc", "2.39"))["name"].endswith("aarch64.AppImage")


def test_mismatched_download_is_never_published_or_executed(tmp_path):
    asset = _asset()
    ran = []
    with pytest.raises(fi.FrontendInstallError, match="does not match"):
        fi.install_darktable(tmp_path, asset=asset, opener=_opener(b"tampered" + FAKE_APPIMAGE),
                             runner=lambda *a, **k: ran.append(a))
    assert ran == []
    assert list((tmp_path / "assets").iterdir()) == []


def test_existing_mismatched_asset_is_not_overwritten(tmp_path):
    asset = _asset()
    (tmp_path / "assets").mkdir()
    existing = tmp_path / "assets" / asset["name"]
    existing.write_bytes(b"user file")
    with pytest.raises(fi.FrontendInstallError, match="not overwriting"):
        fi.download_verified(asset, tmp_path / "assets", opener=_opener(FAKE_APPIMAGE))
    assert existing.read_bytes() == b"user file"


def test_oversized_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(fi, "MAX_ASSET_BYTES", 10)
    with pytest.raises(fi.FrontendInstallError, match="size bound"):
        fi.download_verified(_asset(), tmp_path, opener=_opener(FAKE_APPIMAGE))
    assert list(tmp_path.iterdir()) == []


def test_install_selects_cli_through_wrapper_and_records_identity(tmp_path, pinned):
    calls = []
    wrapper, record = fi.install_darktable(tmp_path, asset=pinned, opener=_opener(FAKE_APPIMAGE, calls))
    output = subprocess.run([str(wrapper), "--version"], capture_output=True, text=True,
                            check=True).stdout
    assert output.strip() == "this is darktable-cli 5.6.2 --version"
    assert record["appimage"]["sha256"] == pinned["sha256"]
    assert record["colab_runtime_verified"] is False
    assert json.loads((wrapper.parent / fi.RECORD_NAME).read_text()) == record
    fi.verify_install(record, full=True)
    identity = fi.identity(record)
    assert str(tmp_path) not in json.dumps(identity)
    # Re-running reuses the verified install without downloading again.
    again, reused = fi.install_darktable(tmp_path, asset=pinned, opener=_opener(b"", calls))
    assert (again, reused) == (wrapper, record) and len(calls) == 1


@pytest.mark.parametrize("mutate", ["cli", "library", "appimage", "wrapper"])
def test_drift_after_install_is_detected(tmp_path, pinned, mutate):
    wrapper, record = fi.install_darktable(tmp_path, asset=pinned, opener=_opener(FAKE_APPIMAGE))
    tree = wrapper.parent / "squashfs-root"
    target = {"cli": tree / "usr" / "bin" / "darktable-cli",
              "library": tree / "usr" / "bin" / "darktable",
              "appimage": tmp_path / "assets" / pinned["name"],
              "wrapper": wrapper}[mutate]
    target.write_bytes(target.read_bytes() + b"\n# changed\n")
    with pytest.raises(fi.FrontendInstallError):
        fi.verify_install(record)


def test_same_size_same_mtime_content_change_needs_full_check(tmp_path, pinned):
    import os

    wrapper, record = fi.install_darktable(tmp_path, asset=pinned, opener=_opener(FAKE_APPIMAGE))
    gui = wrapper.parent / "squashfs-root" / "usr" / "bin" / "darktable"
    info = gui.stat()
    data = bytearray(gui.read_bytes())
    data[-2] = ord("X")
    gui.write_bytes(bytes(data))
    os.utime(gui, ns=(info.st_atime_ns, info.st_mtime_ns))
    fi.verify_install(record)  # cheap per-image recheck is stat based
    with pytest.raises(fi.FrontendInstallError, match="content changed"):
        fi.verify_install(record, full=True)


def test_record_for_other_release_or_digest_is_rejected(tmp_path, pinned):
    _, record = fi.install_darktable(tmp_path, asset=pinned, opener=_opener(FAKE_APPIMAGE))
    other = json.loads(json.dumps(record))
    other["release"]["tag_commit"] = "0" * 40
    with pytest.raises(fi.FrontendInstallError, match="pinned release"):
        fi.verify_install(other)
    forged = json.loads(json.dumps(record))
    forged["asset"]["sha256"] = "f" * 64
    with pytest.raises(fi.FrontendInstallError, match="pinned digest"):
        fi.verify_install(forged)


def test_previous_patch_install_record_is_refused_before_reusing_files(tmp_path, pinned):
    _, record = fi.install_darktable(tmp_path, asset=pinned, opener=_opener(FAKE_APPIMAGE))
    prior = json.loads(json.dumps(record))
    prefix, patch = fi.DARKTABLE_VERSION.rsplit(".", 1)
    prior["release"]["version"] = f"{prefix}.{int(patch) - 1}"
    # Even unchanged on-disk bytes cannot turn an earlier release record into
    # evidence for the new pinned frontend.
    with pytest.raises(fi.FrontendInstallError, match="pinned release"):
        fi.verify_install(prior, full=True)


def test_failed_extraction_leaves_no_install_directory(tmp_path, pinned):
    def failing(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    with pytest.raises(subprocess.CalledProcessError):
        fi.install_darktable(tmp_path, asset=pinned, opener=_opener(FAKE_APPIMAGE), runner=failing)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["assets"]
