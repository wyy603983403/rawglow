"""Safe, non-destructive adapter for :command:`darktable-cli`.

The adapter deliberately builds an argument vector instead of a shell
command. Isolated exports pass private copies of RAW and explicit XMP inputs,
with fresh config/cache directories, to darktable. The exported image is first
written to a sibling temporary file and only published after success.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path


class DarktableError(RuntimeError):
    """Raised when darktable cannot produce a valid export."""


Runner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class ExportOptions:
    """Options supported by the stable ``darktable-cli`` export surface."""

    binary: str = "darktable-cli"
    width: int | None = None
    height: int | None = None
    high_quality: bool = True
    upscale: bool = False
    style: str | None = None
    apply_custom_presets: bool = False
    bit_depth: int | None = None
    disable_opencl: bool = False
    library: str = ":memory:"
    isolated: bool = False


def _positive_or_none(value: int | None, name: str) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def build_export_command(
    source: Path,
    destination: Path,
    *,
    xmp: Path | None = None,
    options: ExportOptions | None = None,
) -> list[str]:
    """Build a deterministic ``darktable-cli`` argument vector.

    ``--library :memory:`` isolates automation from the user's GUI library.
    The optional XMP argument is positional, as required by darktable-cli.
    """

    opts = options or ExportOptions()
    if opts.isolated and (
        opts.style or opts.apply_custom_presets or opts.library != ":memory:"
    ):
        raise ValueError("isolated export requires a memory library and no user style/presets")
    _positive_or_none(opts.width, "width")
    _positive_or_none(opts.height, "height")
    if not opts.binary.strip():
        raise ValueError("darktable binary must not be empty")

    command = [opts.binary, str(source)]
    if xmp is not None:
        command.append(str(xmp))
    # darktable-cli expands the output name as a variable template, in which a
    # backslash is an escape: on Windows pass the forward-slash form it accepts.
    command.append(Path(destination).as_posix() if os.name == "nt" else str(destination))
    if opts.width is not None:
        command.extend(["--width", str(opts.width)])
    if opts.height is not None:
        command.extend(["--height", str(opts.height)])
    command.extend(["--hq", str(opts.high_quality).lower()])
    command.extend(["--upscale", str(opts.upscale).lower()])
    command.extend(
        ["--apply-custom-presets", str(opts.apply_custom_presets).lower()]
    )
    if opts.style:
        command.extend(["--style", opts.style, "--style-overwrite"])
    core_flags: list[str] = []
    if opts.library:
        core_flags.extend(["--library", opts.library])
    if opts.bit_depth is not None:
        if opts.bit_depth not in (8, 16, 32):
            raise ValueError("bit_depth must be 8, 16 or 32")
        core_flags.extend(
            ["--conf", f"plugins/imageio/format/tiff/bpp={opts.bit_depth}"])
    if opts.disable_opencl:
        core_flags.append("--disable-opencl")
    if core_flags:
        command.extend(["--core", *core_flags])
    return command


def _resolve_input(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"{label} is not a file: {resolved}")
    return resolved


def _publish_without_overwrite(temporary: Path, destination: Path) -> None:
    """Publish with an atomic no-clobber hard link on POSIX filesystems."""

    try:
        os.link(temporary, destination)
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite: {destination}") from None
    except OSError:
        # Windows cannot always hard-link a file opened by another process.
        # Re-check immediately before rename; this remains a best-effort
        # fallback while the POSIX path above is race-safe.
        if os.name != "nt":
            raise
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"refusing to overwrite: {destination}")
        os.rename(temporary, destination)
        return
    temporary.unlink()


def export_image(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    xmp: str | os.PathLike[str] | None = None,
    options: ExportOptions | None = None,
    timeout: float | None = 300.0,
    overwrite: bool = False,
    runner: Runner = subprocess.run,
) -> Path:
    """Export one image through darktable without mutating the source.

    Existing destinations are rejected unless ``overwrite`` is explicit.
    A failed or timed-out darktable process never publishes a partial file.
    ``ExportOptions(isolated=True)`` ignores adjacent sidecars and user config;
    pass an XMP explicitly to apply it. Non-isolated mode retains user settings.
    Explicit ``timeout=None`` removes the subprocess deadline; default is 300s.
    """

    if timeout is not None and timeout <= 0:
        raise ValueError("timeout must be greater than zero")
    source_path = _resolve_input(source, "source")
    xmp_path = _resolve_input(xmp, "xmp") if xmp is not None else None
    destination_path = Path(destination).expanduser().absolute()
    parent = destination_path.parent.resolve(strict=True)
    destination_path = parent / destination_path.name
    if not destination_path.suffix:
        raise ValueError("destination must have an image extension")
    if source_path == destination_path:
        raise ValueError("source and destination must be different files")
    if destination_path.is_symlink():
        raise ValueError(f"destination must not be a symlink: {destination_path}")
    if destination_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite: {destination_path}")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.stem}.",
        suffix=destination_path.suffix,
        dir=parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()  # darktable must create the export itself
    command = build_export_command(
        source_path, temporary, xmp=xmp_path, options=options
    )

    try:
        with ExitStack() as stack:
            if options is not None and options.isolated:
                sandbox = Path(stack.enter_context(tempfile.TemporaryDirectory(
                    prefix=".darktable-export-", dir=parent,
                )))
                input_dir = sandbox / "input"
                input_dir.mkdir()
                copied_source = input_dir / source_path.name
                shutil.copyfile(source_path, copied_source)
                command[1] = str(copied_source)
                if xmp_path is not None:
                    copied_xmp = sandbox / "explicit.xmp"
                    shutil.copyfile(xmp_path, copied_xmp)
                    command[2] = str(copied_xmp)
                for name in ("config", "cache"):
                    directory = sandbox / name
                    directory.mkdir()
                    command.extend([f"--{name}dir", str(directory)])
                command.extend(["--conf", "write_sidecar_files=never"])
            result = runner(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
    except subprocess.TimeoutExpired as exc:
        temporary.unlink(missing_ok=True)
        raise DarktableError(f"darktable timed out after {timeout:g}s") from exc
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise DarktableError(f"cannot start darktable: {exc}") from exc

    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        detail = "\n".join(part.strip() for part in (result.stderr, result.stdout)
                           if part and part.strip()) or "no diagnostic output"
        raise DarktableError(
            f"darktable failed with exit code {result.returncode}: {detail[-2000:]}"
        )
    if not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise DarktableError("darktable reported success but produced no image")

    if overwrite:
        os.replace(temporary, destination_path)
    else:
        _publish_without_overwrite(temporary, destination_path)
    return destination_path


def quote_command_for_display(command: Sequence[str]) -> str:
    """Return a display-only representation; never pass it to a shell."""

    import shlex

    return shlex.join(command)
