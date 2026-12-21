from __future__ import annotations

import subprocess
import os
from pathlib import Path

import pytest

from rawglow.darktable import (
    DarktableError,
    ExportOptions,
    build_export_command,
    export_image,
)


def test_build_command_uses_argv_and_memory_library(tmp_path: Path) -> None:
    source = tmp_path / "portrait.ARW"
    xmp = tmp_path / "portrait.ARW.xmp"
    output = tmp_path / "portrait.tif"
    command = build_export_command(
        source,
        output,
        xmp=xmp,
        options=ExportOptions(style="natural portrait", width=2048),
    )
    assert isinstance(command, list)
    expected_output = output.as_posix() if os.name == "nt" else str(output)
    assert command[:4] == ["darktable-cli", str(source), str(xmp), expected_output]
    assert command[-3:] == ["--core", "--library", ":memory:"]
    assert "natural portrait" in command


def test_export_is_atomic_and_does_not_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "portrait.ARW"
    source.write_bytes(b"raw")
    destination = tmp_path / "portrait.tif"
    observed: dict[str, object] = {}

    def fake_runner(command, **kwargs):
        observed["command"] = command
        observed["kwargs"] = kwargs
        Path(command[2]).write_bytes(b"tiff")
        return subprocess.CompletedProcess(command, 0, "", "")

    assert export_image(source, destination, runner=fake_runner) == destination.resolve()
    assert destination.read_bytes() == b"tiff"
    assert observed["kwargs"]["shell"] is False
    with pytest.raises(FileExistsError):
        export_image(source, destination, runner=fake_runner)


def test_failed_export_never_publishes_partial_file(tmp_path: Path) -> None:
    source = tmp_path / "portrait.ARW"
    source.write_bytes(b"raw")
    destination = tmp_path / "portrait.tif"

    def fake_runner(command, **_kwargs):
        Path(command[2]).write_bytes(b"partial")
        return subprocess.CompletedProcess(command, 7, "", "decoder failed")

    with pytest.raises(DarktableError, match="exit code 7"):
        export_image(source, destination, runner=fake_runner)
    assert not destination.exists()
    assert not list(tmp_path.glob(".portrait.*.tif"))


def test_explicit_no_timeout_keeps_isolated_export(tmp_path):
    source = tmp_path / 'original.ARW'
    source.write_bytes(b'raw')
    destination = tmp_path / 'result.tif'

    def runner(command, **kwargs):
        assert kwargs['timeout'] is None
        assert kwargs['shell'] is False
        assert Path(command[1]) != source
        Path(command[2]).write_bytes(b'tiff')
        return subprocess.CompletedProcess(command, 0, '', '')

    export_image(source, destination, options=ExportOptions(isolated=True),
                 timeout=None, runner=runner)
    assert source.read_bytes() == b'raw'
    assert destination.read_bytes() == b'tiff'


@pytest.mark.parametrize('timeout', [0, -1])
def test_invalid_timeout_rejected(tmp_path, timeout):
    with pytest.raises(ValueError, match='timeout'):
        export_image(tmp_path / 'missing.ARW', tmp_path / 'out.tif', timeout=timeout)


def test_source_and_destination_must_differ(tmp_path: Path) -> None:
    source = tmp_path / "portrait.ARW"
    source.write_bytes(b"raw")
    with pytest.raises(ValueError, match="different"):
        export_image(source, source)


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
@pytest.mark.parametrize("explicit_xmp", [False, True])
def test_isolated_export_protects_inputs_and_cleans_sandbox(
    tmp_path: Path, outcome: str, explicit_xmp: bool,
) -> None:
    source = tmp_path / "portrait.ARW"
    source.write_bytes(b"original raw")
    sidecar = tmp_path / "portrait.ARW.xmp"
    sidecar.write_bytes(b"original sidecar")
    destination = tmp_path / "portrait.tif"

    def run(command, **kwargs):
        copied = Path(command[1])
        assert copied != source
        assert copied.read_bytes() == b"original raw"
        assert not copied.with_name(copied.name + ".xmp").exists()
        copied.write_bytes(b"simulated decoder mutation")
        if explicit_xmp:
            copied_xmp = Path(command[2])
            assert copied_xmp != sidecar
            assert copied_xmp.read_bytes() == b"original sidecar"
            copied_xmp.write_bytes(b"simulated sidecar mutation")
        for flag in ("--configdir", "--cachedir"):
            index = command.index(flag)
            assert index > command.index("--core")
            directory = Path(command[index + 1])
            assert directory.is_dir() and not list(directory.iterdir())
        assert "write_sidecar_files=never" in command
        Path(command[3 if explicit_xmp else 2]).write_bytes(b"export")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 7 if outcome == "failure" else 0, "", "")

    kwargs = {"options": ExportOptions(isolated=True), "runner": run,
              "xmp": sidecar if explicit_xmp else None}
    if outcome == "success":
        export_image(source, destination, **kwargs)
        assert destination.read_bytes() == b"export"
    else:
        with pytest.raises(DarktableError):
            export_image(source, destination, **kwargs)
        assert not destination.exists()
    assert source.read_bytes() == b"original raw"
    assert sidecar.read_bytes() == b"original sidecar"
    assert not list(tmp_path.glob(".darktable-export-*"))
    assert not list(tmp_path.glob(".portrait.*.tif"))


@pytest.mark.parametrize("settings", [
    {"style": "user style"}, {"apply_custom_presets": True}, {"library": "user.db"},
])
def test_isolated_export_rejects_user_configuration(settings, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="isolated export"):
        build_export_command(tmp_path / "input.ARW", tmp_path / "output.tif",
                             options=ExportOptions(isolated=True, **settings))


def test_isolated_copy_failure_preserves_existing_output(tmp_path: Path, monkeypatch) -> None:
    from rawglow import darktable

    source = tmp_path / "portrait.ARW"
    source.write_bytes(b"protected raw")
    output = tmp_path / "portrait.tif"
    output.write_bytes(b"previous output")

    def fail_copy(src, dst):
        Path(dst).write_bytes(b"partial copy")
        raise OSError("synthetic disk full")

    def must_not_run(*args, **kwargs):
        pytest.fail("decoder must not run with incomplete input")

    monkeypatch.setattr(darktable.shutil, "copyfile", fail_copy)
    with pytest.raises(DarktableError, match="synthetic disk full"):
        export_image(source, output, options=ExportOptions(isolated=True),
                     overwrite=True, runner=must_not_run)
    assert source.read_bytes() == b"protected raw"
    assert output.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".darktable-export-*"))
    assert not list(tmp_path.glob(".portrait.*.tif"))


def test_windows_output_path_uses_forward_slashes(monkeypatch) -> None:
    # darktable-cli treats backslashes in the output template as escapes.
    from pathlib import PureWindowsPath

    import rawglow.darktable as dt

    monkeypatch.setattr(dt.os, "name", "nt")
    monkeypatch.setattr(dt, "Path", PureWindowsPath)
    command = dt.build_export_command(PureWindowsPath(r"D:\in\a.ARW"),
                                      PureWindowsPath(r"D:\a\_temp\out.tif"))
    assert r"D:/a/_temp/out.tif" in command
