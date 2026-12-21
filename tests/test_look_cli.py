"""`look` CLI wiring and the local job store, on synthetic fixtures only."""

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from rawglow import cli, colab_native
from rawglow.colab_jobs import ARTIFACT_NAMES, MANIFEST_NAME
from rawglow.faces import YUNET_NAME
from rawglow.local_jobs import LocalJobs
from rawglow.look import LOOK_PRESETS, LOOK_V1
from rawglow.matte import MODNET_NAME

COMMIT = "b" * 40


def test_cli_preset_names_match_look_presets():
    assert sorted(cli.LOOK_PRESET_NAMES) == sorted(LOOK_PRESETS)
    assert LOOK_PRESETS["vivid"] == LOOK_V1


def test_rich_excludes_both_face_boxes_and_people_from_sky():
    from rawglow.people_colour import colour_exclusion

    matte = np.zeros((64, 80), dtype=np.float32)
    matte[10:18, 55:65] = 1
    sky, face, audit = colour_exclusion(matte.shape, [{"x": 8, "y": 8, "w": 16, "h": 24}], matte)
    assert np.all(sky[8:32, 8:24] == 1)
    assert np.all(face[8:32, 8:24] == 1)
    assert np.all(sky[10:18, 55:65] == 1)
    assert np.all(face[10:18, 55:65] == 0)
    assert sky[-1, -1] == 0
    assert audit["skin_parameters_changed"] is False


def test_look_command_passes_clean_checkout_models_and_local_store(tmp_path, monkeypatch, capsys):
    calls = []
    original_import = builtins.__import__

    def no_upscale(name, globals=None, locals=None, fromlist=(), level=0):
        if name.endswith("upscale") or "upscale" in (fromlist or ()):
            pytest.fail("default look imported the SR module")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_upscale)
    monkeypatch.setenv("RAWGLOW_PROJECT_ROOT", str(tmp_path / "repo"))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=COMMIT + "\n"))

    def fake(**kwargs):
        calls.append(kwargs)
        return {"completed": ["x"], "failed": [], "quality_approved": False}

    monkeypatch.setattr(colab_native, "run_native_baseline", fake)
    models, out = tmp_path / "models", tmp_path / "out"
    assert cli.main(["look", str(tmp_path / "raw"), str(out), "--models", str(models),
                     "--preset", "natural", "--cpu-budget", "3"]) == 0
    (kwargs,) = calls
    assert kwargs["repo_dir"] == (tmp_path / "repo").resolve() and kwargs["repo_commit"] == COMMIT
    assert kwargs["output_dir"] == out / "attempts" and kwargs["cpu_budget"] == 3
    assert kwargs["darktable_install"] is None
    assert "upscale" not in kwargs
    assert isinstance(kwargs["jobs"], LocalJobs) and kwargs["jobs"].root == out / "jobs"
    assert kwargs["look"] == {"params": LOOK_PRESETS["natural"], "retouch": "natural",
                              "face_model": models / YUNET_NAME,
                              "matte_model": models / MODNET_NAME}
    printed = json.loads(capsys.readouterr().out)
    assert printed["quality_approved"] is False and printed["jobs_dir"] == str(out / "jobs")


def test_look_command_passes_pinned_install_record(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=COMMIT))
    monkeypatch.setattr(colab_native, "run_native_baseline",
                        lambda **kw: calls.append(kw) or {"completed": [], "failed": []})
    record = {"schema_version": 1, "wrapper": {"path": "/x/darktable-cli"}}
    path = tmp_path / "install.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert cli.main(["look", "in", "out", "--models", "m", "--darktable-install", str(path)]) == 0
    assert calls[0]["darktable_install"] == record
    assert calls[0]["look"]["params"] == LOOK_PRESETS["rich"]
    assert calls[0]["look"]["protect_people"] is True
    assert calls[0]["look"]["scene_model"] == Path("m/oneformer")


def test_look_command_rejects_missing_install_record(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=COMMIT))
    monkeypatch.setattr(colab_native, "run_native_baseline", lambda **kw: pytest.fail("ran"))
    missing = tmp_path / "missing.json"
    assert cli.main(["look", "in", "out", "--models", "m", "--darktable-install", str(missing)]) == 1
    assert "error:" in capsys.readouterr().err


def test_look_command_reports_refusal_as_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=COMMIT))

    def refuse(**kwargs):
        raise ValueError("code checkout differs from fixed commit or contains changes")

    monkeypatch.setattr(colab_native, "run_native_baseline", refuse)
    assert cli.main(["look", "in", "out", "--models", "m"]) == 1
    assert "contains changes" in capsys.readouterr().err


def test_look_requires_models_argument(capsys):
    with pytest.raises(SystemExit):
        cli.main(["look", "in", "out"])
    assert "--models" in capsys.readouterr().err


def test_look_command_passes_explicit_cuda_device(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=COMMIT))
    monkeypatch.setattr(colab_native, "run_native_baseline",
                        lambda **kw: calls.append(kw) or {"completed": [], "failed": []})
    assert cli.main(["look", "in", "out", "--models", "m", "--backend", "cuda", "--device", "1"]) == 0
    assert calls[0]["backend"] == "cuda" and calls[0]["device"] == 1
    assert "upscale" not in calls[0]


@pytest.mark.parametrize("strength", [None, "0.3"])
def test_look_command_passes_only_explicit_upscale(tmp_path, monkeypatch, strength):
    from rawglow import upscale

    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=COMMIT))
    monkeypatch.setattr(colab_native, "run_native_baseline",
                        lambda **kw: calls.append(kw) or {"completed": [], "failed": []})
    models = tmp_path / "models"
    args = ["look", "in", "out", "--models", str(models), "--backend", "cuda",
            "--device", "1", "--upscale", "2"]
    if strength is not None:
        args += ["--upscale-strength", strength]
    assert cli.main(args) == 0
    assert calls[0]["upscale"] == {"scale": 2, "strength": 0.5 if strength is None else 0.3,
                                   "model": models / upscale.MODEL_NAME}
    assert calls[0]["backend"] == "cuda" and calls[0]["device"] == 1


@pytest.mark.parametrize("options", [
    ["--upscale-strength", "0.5"],
    ["--upscale", "2"],
    ["--backend", "cuda", "--upscale", "2", "--upscale-strength", "nan"],
    ["--backend", "cuda", "--upscale", "2", "--upscale-strength", "inf"],
    ["--backend", "cuda", "--upscale", "2", "--upscale-strength", "-0.1"],
    ["--backend", "cuda", "--upscale", "2", "--upscale-strength", "1.1"],
])
def test_invalid_upscale_cli_stops_before_checkout_or_processing(monkeypatch, capsys, options):
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("queried checkout"))
    monkeypatch.setattr(colab_native, "run_native_baseline", lambda **kw: pytest.fail("ran pipeline"))
    assert cli.main(["look", "in", "out", "--models", "m", *options]) == 1
    assert "error:" in capsys.readouterr().err


@pytest.fixture
def local(tmp_path, monkeypatch):
    from rawglow import lens_correction
    from rawglow.core.float_color import srgb_profile_bytes

    inputs, outputs, store = tmp_path / "inputs", tmp_path / "attempts", tmp_path / "jobs"
    inputs.mkdir()
    binary = tmp_path / "darktable-cli"
    binary.write_bytes(b"synthetic binary, not executed")
    icc = srgb_profile_bytes()
    pixels = np.arange(4 * 9 * 3, dtype=np.uint16).reshape(4, 9, 3) * 600
    exported = []

    def export(source, destination, *, options, timeout):
        exported.append(source.name)
        tifffile.imwrite(destination, pixels, photometric="rgb",
                         extratags=[(34675, "B", len(icc), icc, False)])

    def corrected(source, destination, *, options, timeout, exporter):
        exporter(source, destination, options=options, timeout=timeout)
        return {"status": "synthetic_lens_execution", "quality_approved": False}

    monkeypatch.setattr(colab_native, "verify_checkout", lambda *args: None)
    monkeypatch.setattr(colab_native, "environment_record", lambda: {"test": "synthetic"})
    monkeypatch.setattr(colab_native.shutil, "which", lambda _: str(binary))
    monkeypatch.setattr(colab_native.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout="this is darktable-cli 5.6.2"))
    monkeypatch.setattr(colab_native, "export_image", export)
    monkeypatch.setattr(colab_native, "export_lens_corrected", corrected)
    monkeypatch.setattr(lens_correction, "read_exif", lambda _: {"make": "F", "model": "F", "iso": 100})
    (inputs / "a.ARW").write_bytes(b"synthetic RAW fixture")

    def run():
        return colab_native.run_native_baseline(
            repo_dir=tmp_path, repo_commit=COMMIT, input_dir=inputs, output_dir=outputs,
            jobs=LocalJobs(store))

    return SimpleNamespace(run=run, store=store, exported=exported, inputs=inputs)


def test_local_store_publishes_verified_job_and_resumes(local):
    report = local.run()
    assert len(report["completed"]) == 1 and report["quality_approved"] is False
    (folder,) = local.store.iterdir()
    assert sorted(p.name for p in folder.iterdir()) == sorted([*ARTIFACT_NAMES, MANIFEST_NAME])
    local.run()
    assert local.exported == ["a.ARW"]
    assert (local.inputs / "a.ARW").read_bytes() == b"synthetic RAW fixture"


@pytest.mark.parametrize("damage", ["corrupt", "remove", "manifest"])
def test_damaged_local_job_is_processed_again(local, damage):
    local.run()
    (folder,) = local.store.iterdir()
    if damage == "corrupt":
        (folder / "image.png").write_bytes(b"not the published preview")
    elif damage == "remove":
        (folder / "image.json").unlink()
    else:
        (folder / MANIFEST_NAME).write_text("{", encoding="utf-8")
    local.run()
    assert local.exported == ["a.ARW", "a.ARW"]
    assert LocalJobs(local.store).complete(json.loads(
        (folder / MANIFEST_NAME).read_bytes())["job"])
