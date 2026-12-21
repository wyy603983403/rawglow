"""Command-line interface for RawGlow."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .darktable import DarktableError, ExportOptions, export_image

LOOK_PRESET_NAMES = ("natural", "vivid", "rich")


def project_root() -> Path:
    """The git checkout that holds this source tree (override: RAWGLOW_PROJECT_ROOT)."""
    override = os.environ.get("RAWGLOW_PROJECT_ROOT")
    return Path(override).resolve() if override else Path(__file__).resolve().parents[2]


def _add_darktable_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--darktable-bin", default="darktable-cli")
    parser.add_argument("--xmp", type=Path)
    parser.add_argument("--style")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--darktable-timeout", type=float, default=300.0)


def _export_options(args: argparse.Namespace) -> ExportOptions:
    return ExportOptions(
        binary=args.darktable_bin,
        width=args.width,
        height=args.height,
        style=args.style,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rawglow",
        description="RawGlow: automatic, non-destructive RAW finishing on top of darktable",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    doctor = sub.add_parser("doctor", help="check local runtime prerequisites")
    doctor.add_argument("--darktable-bin", default="darktable-cli")
    doctor.add_argument("--strict", action="store_true")

    export = sub.add_parser("darktable-export", help="export one image via darktable")
    export.add_argument("source", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--overwrite", action="store_true")
    _add_darktable_options(export)

    look = sub.add_parser(
        "look", help="RAW folder -> 16-bit TIFF masters (CPU by default)"
    )
    look.add_argument("input_dir", type=Path)
    look.add_argument("output_dir", type=Path)
    look.add_argument(
        "--models",
        type=Path,
        required=True,
        help="directory holding the pinned YuNet and MODNet ONNX files",
    )
    look.add_argument("--retouch", choices=("natural", "strong", "off"), default="natural")
    look.add_argument("--preset", choices=sorted(LOOK_PRESET_NAMES), default="rich")
    look.add_argument("--cpu-budget", type=int, default=2)
    look.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    look.add_argument("--device", type=int, default=0,
                      help="CUDA-visible device ordinal for --backend cuda (default 0)")
    look.add_argument("--upscale", type=int, choices=(2,),
                      help="write an additional x2 TIFF after look; requires --backend cuda")
    look.add_argument("--upscale-strength", type=float,
                      help="GAN fraction from 0 to 1 for --upscale 2 (default 0.5)")
    look.add_argument(
        "--darktable-install",
        type=Path,
        help="install.json of the pinned Darktable 5.6.2 AppImage; "
        "without it darktable-cli on PATH is used and recorded as unverified",
    )

    models = sub.add_parser("models", help="manage the model files")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    download = models_sub.add_parser(
        "download", help="download the models from upstream and verify their SHA-256")
    download.add_argument("directory", type=Path)
    download.add_argument("--no-scene", action="store_true",
                          help="skip OneFormer (only needed for the rich preset)")
    download.add_argument("--no-portrait", action="store_true",
                          help="skip the face retouch models (then run look with --retouch off)")
    return parser


def _doctor(binary: str, strict: bool) -> int:
    failures: list[str] = []
    unverified: list[str] = []
    print(f"PASS Python {sys.version.split()[0]}")
    root = project_root()
    if (root / ".git").exists():
        print(f"PASS git checkout {root}")
    else:
        failures.append(f"{root} is not a git checkout; `look` must run from a clone")
    for tool in ("exiftool", "git"):
        if shutil.which(tool):
            print(f"PASS {tool}")
        else:
            failures.append(f"{tool} not found on PATH")
    resolved = shutil.which(binary)
    if resolved:
        print(f"PASS darktable-cli={resolved}")
    else:
        unverified.append(f"darktable executable not found: {binary}")
    for item in failures:
        print(f"FAIL {item}", file=sys.stderr)
    for item in unverified:
        print(f"UNVERIFIED {item}", file=sys.stderr)
    if failures or (strict and unverified):
        return 1
    return 2 if unverified else 0


def _look(args: argparse.Namespace) -> int:
    """Run the look lane from a clean checkout; results land in OUTPUT/jobs."""
    from .colab_native import run_native_baseline
    from .faces import YUNET_NAME
    from .local_jobs import LocalJobs
    from .look import LOOK_PRESETS
    from .matte import MODNET_NAME
    from .oneformer import DIRECTORY as ONEFORMER_DIRECTORY

    upscale_spec = None
    if args.upscale is None and args.upscale_strength is not None:
        raise ValueError("--upscale-strength requires --upscale 2")
    if args.upscale is not None:
        from . import upscale
        upscale_spec = upscale.validate_options(args.upscale, args.upscale_strength,
                                                backend=args.backend)
        upscale_spec = {**upscale_spec, "model": args.models / upscale.MODEL_NAME}

    root = project_root()
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    output = args.output_dir
    install = None
    if args.darktable_install is not None:
        install = json.loads(args.darktable_install.read_text(encoding="utf-8"))
    report = run_native_baseline(
        repo_dir=root,
        repo_commit=commit,
        input_dir=args.input_dir,
        output_dir=output / "attempts",
        jobs=LocalJobs(output / "jobs"),
        cpu_budget=args.cpu_budget,
        darktable_install=install,
        backend=args.backend,
        device=args.device,
        look={
            "params": LOOK_PRESETS[args.preset],
            "retouch": args.retouch,
            **({"protect_people": True, "scene_model": args.models / ONEFORMER_DIRECTORY}
               if args.preset == "rich" else {}),
            "face_model": args.models / YUNET_NAME,
            "matte_model": args.models / MODNET_NAME,
        },
        **({"upscale": upscale_spec} if upscale_spec is not None else {}),
    )
    print(json.dumps({**report, "jobs_dir": str(output / "jobs")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "doctor":
            return _doctor(args.darktable_bin, args.strict)
        if args.command == "darktable-export":
            result = export_image(
                args.source,
                args.destination,
                xmp=args.xmp,
                options=_export_options(args),
                timeout=args.darktable_timeout,
                overwrite=args.overwrite,
            )
        elif args.command == "look":
            return _look(args)
        elif args.command == "models":
            from .model_download import download_models

            try:
                download_models(args.directory, scene=not args.no_scene,
                                portrait=not args.no_portrait)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"error: download failed: {exc}", file=sys.stderr)
                return 1
            return 0
        else:  # defensive: argparse owns the command vocabulary
            parser.error(f"unknown command: {args.command}")
        print(result)
        return 0
    except (
        DarktableError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
