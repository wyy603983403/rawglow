from __future__ import annotations

import subprocess
import sys

from rawglow.cli import build_parser, main


def test_module_entrypoint_prints_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "rawglow"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "RawGlow" in result.stdout


def test_cli_offers_only_the_raw_finishing_commands() -> None:
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    assert sorted(sub.choices) == ["darktable-export", "doctor", "look", "models"]


def test_cli_rejects_missing_input(capsys) -> None:
    assert main(["darktable-export", "/missing/source.ARW", "out.tif"]) == 1
    assert "error:" in capsys.readouterr().err
