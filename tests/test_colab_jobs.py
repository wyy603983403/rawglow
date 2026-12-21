"""Real TIFF/PNG fixtures and actual resume/upload orchestration, no GPU claims."""

import sys
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image

from rawglow import colab_native
from rawglow.colab_jobs import (
    ARTIFACT_NAMES,
    MANIFEST_NAME,
    build_completion,
    canonical_bytes,
    file_record,
    job_identity,
    matching_transfer,
    remote_completion_matches,
    safe_component,
)
from rawglow.dependency_lock import DependencyLockError

COMMIT = "a" * 40


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from rawglow import lens_correction
    from rawglow.core.float_color import srgb_profile_bytes

    # The native adapter sets this process-wide budget. Register it with
    # monkeypatch so fixture teardown restores the caller's environment.
    monkeypatch.setenv("PIC_CPU_BUDGET", "2")
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.mkdir()
    outputs.mkdir()
    binary = tmp_path / "darktable-cli"
    binary.write_bytes(b"synthetic binary, not executed")
    icc = srgb_profile_bytes()
    pixels = np.arange(6 * 7104 * 3, dtype=np.uint32).reshape(6, 7104, 3).astype(np.uint16)
    nodes = {"refined": {"id": "refined", "name": "refined", "mimeType": colab_native.FOLDER_MIME}}
    contents, parents, exported, uploaded, failures = {}, {}, [], [], set()
    after_upload = [None]

    def add(parent, name, content):
        matches = [key for key, item in nodes.items()
                   if parents.get(key) == parent and item["name"] == name]
        identifier = matches[0] if matches else str(len(nodes))
        nodes[identifier] = {"id": identifier, "name": name, "mimeType": "application/octet-stream",
                             "size": str(len(content)), "sha256Checksum": hashlib.sha256(content).hexdigest(),
                             "md5Checksum": hashlib.md5(content).hexdigest()}
        parents[identifier], contents[identifier] = parent, content
        return identifier

    def children(parent):
        return [dict(item) for key, item in nodes.items() if parents.get(key) == parent]

    class Request:
        def __init__(self, result):
            self.result = result
        def execute(self):
            return self.result

    class Files:
        def create(self, *, body, fields):
            assert fields == "id" and body["mimeType"] == colab_native.FOLDER_MIME
            identifier = str(len(nodes))
            nodes[identifier] = {"id": identifier, "name": body["name"], "mimeType": body["mimeType"]}
            parents[identifier] = body["parents"][0]
            return Request({"id": identifier})
        def get_media(self, *, fileId):
            return Request(contents[fileId])

    def upload(path, parent):
        if path.name in failures:
            raise RuntimeError("synthetic upload interruption")
        uploaded.append(path.name)
        add(parent, path.name, path.read_bytes())
        if after_upload[0]:
            after_upload[0](path)

    def export(source, destination, *, options, timeout):
        assert options.bit_depth == 16 and options.disable_opencl and options.isolated
        assert options.width is None and options.height is None and timeout is None
        exported.append(source.name)
        tifffile.imwrite(destination, pixels, photometric="rgb",
                         extratags=[(34675, "B", len(icc), icc, False)])
        if source.stem == "a_bad":
            raise RuntimeError("synthetic export failure")

    def corrected(source, destination, *, options, timeout, exporter):
        # Orchestration fixture only; real module serialization/execution
        # handling is exercised separately in test_native_lens.py.
        exporter(source, destination, options=options, timeout=timeout)
        return {"status": "synthetic_lens_execution", "quality_approved": False}

    monkeypatch.setattr(colab_native, "verify_checkout", lambda *args: None)
    monkeypatch.setattr(colab_native, "environment_record", lambda: {"test": "synthetic"})
    monkeypatch.setattr(colab_native.shutil, "which", lambda _: str(binary))
    monkeypatch.setattr(colab_native.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout="this is darktable-cli 5.6.2"))
    monkeypatch.setattr(colab_native, "export_image", export)
    monkeypatch.setattr(colab_native, "export_lens_corrected", corrected)
    monkeypatch.setattr(lens_correction, "read_exif", lambda _: {"make": "Fixture", "model": "Fixture", "iso": 400})

    def run(**kwargs):
        return colab_native.run_native_baseline(
            repo_dir=tmp_path, repo_commit=COMMIT, input_dir=inputs, output_dir=outputs,
            drive=SimpleNamespace(files=Files), refined_folder="refined", children=children,
            upload=upload, **kwargs)

    return SimpleNamespace(run=run, inputs=inputs, outputs=outputs, nodes=nodes, contents=contents,
                           add=add, children=children, pixels=pixels, icc=icc, exported=exported,
                           uploaded=uploaded, failures=failures, after_upload=after_upload)


def raw(rig, name="test.ARW"):
    path = rig.inputs / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic RAW fixture")
    return path


def test_native_master_beyond_old_limit_is_exact_and_resume_is_bound(rig):
    source = raw(rig)
    sidecar = source.with_suffix(".xmp")
    sidecar.write_bytes(b"original sidecar must not be applied or changed")
    report = rig.run()
    assert len(report["completed"]) == 1 and report["quality_approved"] is False
    master = next(rig.outputs.glob("*/image.tif"))
    assert np.array_equal(tifffile.imread(master), rig.pixels)
    with tifffile.TiffFile(master) as image:
        assert image.pages[0].shape == (6, 7104, 3)
        assert bytes(image.pages[0].tags[34675].value) == rig.icc
    with Image.open(master.with_suffix(".png")) as preview:
        assert preview.size == (7104, 6) and preview.info["icc_profile"] == rig.icc
    manifest = json.loads(master.with_name(MANIFEST_NAME).read_bytes())
    assert manifest["job"]["payload"]["recipe"]["pipeline"]["work_long"] is None
    assert manifest["job"]["payload"]["recipe"]["models"] == []
    assert rig.uploaded == [*ARTIFACT_NAMES, MANIFEST_NAME]
    rig.run()
    assert rig.exported == [source.name]
    assert source.read_bytes() == b"synthetic RAW fixture"
    assert sidecar.read_bytes() == b"original sidecar must not be applied or changed"
    assert not list(rig.outputs.glob("*/develop-*"))


def test_old_filename_triplet_never_authorizes_skip(rig):
    raw(rig)
    for name in ("test.tif", "test.png", "test.json"):
        rig.add("refined", name, b"old unbound output")
    rig.run()
    assert rig.exported == ["test.ARW"]
    assert all(item["name"].startswith("job-") or item["name"].startswith("test.")
               for item in rig.children("refined"))


def test_partial_upload_has_no_marker_and_retry_preserves_old_local_attempt(rig):
    raw(rig)
    rig.failures.add("image.png")
    with pytest.raises(RuntimeError, match="failed image"):
        rig.run()
    assert MANIFEST_NAME not in rig.uploaded
    old_master = next(rig.outputs.glob("*/image.tif"))
    old_hash = file_record(old_master)
    rig.failures.clear()
    rig.run()
    assert len(rig.exported) == 2 and file_record(old_master) == old_hash
    rig.run()
    assert len(rig.exported) == 2


@pytest.mark.parametrize("artifact", ["image.tif", "image.png", "image.json", MANIFEST_NAME])
def test_remote_corruption_requires_fresh_processing(rig, artifact):
    raw(rig)
    rig.run()
    identifier = next(key for key, item in rig.nodes.items() if item["name"] == artifact)
    rig.contents[identifier] = b"corrupt fixture"
    rig.nodes[identifier].update(size="15", sha256Checksum=hashlib.sha256(b"corrupt fixture").hexdigest())
    rig.run()
    assert len(rig.exported) == 2


def test_source_or_environment_change_creates_new_version_and_keeps_prior_result(rig, monkeypatch):
    source = raw(rig)
    rig.run()
    old = {path: file_record(path) for path in rig.outputs.glob("*/image.tif")}
    source.write_bytes(b"different synthetic RAW content")
    rig.run()
    monkeypatch.setattr(colab_native, "environment_record", lambda: {"test": "changed"})
    rig.run()
    assert len(rig.exported) == 3
    assert len({item["name"] for item in rig.children("refined")}) == 3
    assert all(file_record(path) == record for path, record in old.items())


@pytest.mark.parametrize("kind", ["previous_patch", "version_prefix"])
def test_non_pinned_frontend_is_refused_before_export(rig, monkeypatch, kind):
    raw(rig)
    version = colab_native.DARKTABLE_VERSION
    prefix, patch = version.rsplit(".", 1)
    reported = f"{prefix}.{int(patch) - 1}" if kind == "previous_patch" else version + "0"
    monkeypatch.setattr(colab_native.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=f"this is darktable-cli {reported}"))
    with pytest.raises(ValueError, match="bound to Darktable"):
        rig.run()
    assert rig.exported == [] and rig.uploaded == []


def test_frontend_upgrade_creates_new_job_and_preserves_previous_result(rig, monkeypatch):
    raw(rig)
    current = colab_native.DARKTABLE_VERSION
    prefix, patch = current.rsplit(".", 1)
    previous = f"{prefix}.{int(patch) - 1}"
    monkeypatch.setattr(colab_native, "DARKTABLE_VERSION", previous)
    monkeypatch.setattr(colab_native.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=f"this is darktable-cli {previous}"))
    old_job = rig.run()["completed"][0]
    old_files = {path: file_record(path) for path in rig.outputs.glob("*/image.*")}

    monkeypatch.setattr(colab_native, "DARKTABLE_VERSION", current)
    monkeypatch.setattr(colab_native.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=f"this is darktable-cli {current}"))
    new_job = rig.run()["completed"][0]
    assert new_job != old_job and len(rig.exported) == 2
    assert len(rig.children("refined")) == 2
    assert all(file_record(path) == record for path, record in old_files.items())
    assert rig.run()["completed"] == [new_job]
    assert len(rig.exported) == 2  # only the matching new frontend resumes


@pytest.mark.parametrize("names", [("same.ARW", "same.NEF"), ("a.one.ARW", "a.two.ARW"),
                                   ("one/same.ARW", "two/same.ARW")])
def test_flat_name_collisions_have_separate_source_bound_jobs(rig, names):
    for name in names:
        raw(rig, name)
    rig.run()
    assert len(rig.exported) == 2 and len(rig.children("refined")) == 2
    rig.run()
    assert len(rig.exported) == 2


@pytest.mark.parametrize("mutation", ["source", "output", "environment"])
def test_upload_mutation_never_publishes_completion(rig, monkeypatch, mutation):
    source = raw(rig)
    def mutate(path):
        if path.name != "image.tif":
            return
        if mutation == "source":
            source.write_bytes(b"changed during upload")
        elif mutation == "output":
            path.write_bytes(b"changed output")
        else:
            monkeypatch.setattr(colab_native, "environment_record", lambda: {"test": "mutated"})
    rig.after_upload[0] = mutate
    with pytest.raises(RuntimeError, match="failed image"):
        rig.run()
    assert MANIFEST_NAME not in rig.uploaded


def test_export_failure_does_not_starve_other_images_or_green_batch(rig):
    raw(rig, "a_bad.ARW")
    raw(rig, "b_good.ARW")
    with pytest.raises(RuntimeError, match="1 failed image"):
        rig.run()
    assert rig.exported == ["a_bad.ARW", "b_good.ARW"]
    assert rig.uploaded == [*ARTIFACT_NAMES, MANIFEST_NAME]
    assert not list(rig.outputs.glob("*/develop-*"))


def test_processor_cannot_mutate_a_recipe_and_publish_under_old_identity(rig, monkeypatch):
    from rawglow.colab_jobs import run_batch

    raw(rig)
    def intercept(**params):
        processor = params["process"]
        def changed_processor(source, destination, context, recipe):
            icc = processor(source, destination, context, recipe)
            recipe["scale"] = 4
            return icc
        params["process"] = changed_processor
        return run_batch(**params)
    monkeypatch.setattr(colab_native, "run_batch", intercept)
    with pytest.raises(RuntimeError, match="failed image"):
        rig.run()
    assert not rig.uploaded


@pytest.mark.parametrize("params", [{"raw_engine": "rawpy"}, {"native_resolution": False},
                                    {"cpu_budget": True}, {"cpu_budget": 0}])
def test_legacy_precision_and_silent_resize_are_rejected_before_processing(rig, params):
    raw(rig)
    with pytest.raises(ValueError):
        rig.run(**params)
    assert not rig.exported and not rig.uploaded


def test_symlink_input_is_rejected_before_processing(rig, tmp_path):
    source = tmp_path / "outside.ARW"
    source.write_bytes(b"outside fixture")
    (rig.inputs / "linked.ARW").symlink_to(source)
    with pytest.raises(ValueError, match="ordinary"):
        rig.run()
    assert not rig.exported


@pytest.mark.parametrize("name", ["../x", "/x", "..", "", "a\\b", "a\x00b"])
def test_unsafe_download_names_fail(name):
    with pytest.raises(ValueError, match="unsafe"):
        safe_component(name)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), {1: "ambiguous"}, (1, 2), object()])
def test_recipe_rejects_ambiguous_or_nonfinite_values(invalid):
    with pytest.raises(ValueError, match="JSON"):
        canonical_bytes({"value": invalid})


@pytest.mark.parametrize("key", ["code", "model_sha", "precision", "tile", "strength"])
def test_job_identity_binds_every_processing_decision(key):
    source = {"sha256": "a" * 64, "relative_name": "fixture.ARW"}
    recipe = {"code": "b" * 40, "model_sha": "c" * 64, "precision": "fp32", "tile": 1024,
              "strength": .42}
    old = job_identity(source, recipe)
    recipe[key] = "different"
    assert job_identity(source, recipe)["id"] != old["id"]
    assert old["payload"]["recipe"][key] != "different"


def test_transfer_checksum_is_mandatory_and_sha256_takes_precedence(tmp_path):
    path = tmp_path / "fixture"
    path.write_bytes(b"synthetic")
    record = file_record(path)
    remote = {"name": path.name, "size": str(record["bytes"])}
    assert not matching_transfer(record, remote)
    remote["md5Checksum"] = record["md5"]
    assert matching_transfer(record, remote)
    remote["sha256Checksum"] = "0" * 64
    assert not matching_transfer(record, remote)


def test_master_readback_rejects_wrong_depth_shape_icc_or_truncated_payload(rig):
    raw(rig)
    rig.run()
    master = next(rig.outputs.glob("*/image.tif"))
    manifest = json.loads(master.with_name(MANIFEST_NAME).read_bytes())
    backup = master.read_bytes()
    for mode in ("u8", "shape", "icc", "truncated"):
        if mode == "truncated":
            master.write_bytes(backup[:len(backup) // 2])
        else:
            pixels = rig.pixels.astype(np.uint8) if mode == "u8" else rig.pixels
            if mode == "shape":
                pixels = pixels[:, :-1]
            tags = [] if mode == "icc" else [(34675, "B", len(rig.icc), rig.icc, False)]
            tifffile.imwrite(master, pixels, photometric="rgb", extratags=tags)
        with pytest.raises((ValueError, tifffile.TiffFileError)):
            build_completion(manifest["job"], master.parent, shape=rig.pixels.shape, icc=rig.icc)
    master.write_bytes(backup)


def test_duplicate_remote_artifact_or_wrong_manifest_job_cannot_resume(rig):
    raw(rig)
    rig.run()
    manifest = json.loads(next(rig.outputs.glob("*/completion.json")).read_bytes())
    job = manifest["job"]
    folder = next(item["id"] for item in rig.children("refined"))
    files = rig.children(folder)
    assert remote_completion_matches(manifest, job, files)
    assert not remote_completion_matches(manifest, job, files + [files[0]])
    manifest["job"] = {"id": "wrong"}
    assert not remote_completion_matches(manifest, job, files)


def test_fixed_checkout_requires_exact_head_and_clean_status(tmp_path, monkeypatch):
    def result(head, status):
        monkeypatch.setattr(colab_native.subprocess, "run", lambda command, **kwargs: SimpleNamespace(
            stdout=head if "rev-parse" in command else status))
    for head, status in (("b" * 40, ""), (COMMIT, " M code.py"), (COMMIT, "?? extra.py")):
        result(head, status)
        with pytest.raises(ValueError, match="checkout"):
            colab_native.verify_checkout(tmp_path, COMMIT)
    result(COMMIT, "")
    colab_native.verify_checkout(tmp_path, COMMIT)
    with pytest.raises(ValueError, match="fixed"):
        colab_native.verify_checkout(tmp_path, "main")


def _pinned_install(tmp_path, monkeypatch):
    import io

    from rawglow import frontend_install as fi
    from tests.test_frontend_install import FAKE_APPIMAGE

    digest = hashlib.sha256(FAKE_APPIMAGE).hexdigest()
    monkeypatch.setitem(fi.ASSETS, "x86_64", dict(fi.ASSETS["x86_64"], sha256=digest))
    asset = dict(fi.ASSETS["x86_64"], machine="x86_64", glibc="2.35")
    return fi.install_darktable(tmp_path / "frontend", asset=asset,
                                opener=lambda url, timeout: io.BytesIO(FAKE_APPIMAGE))


def _dependency_lock(tmp_path, monkeypatch):
    import platform
    import sys

    from rawglow import dependency_lock as dl

    path = tmp_path / "requirements" / dl.lock_name()
    path.parent.mkdir(exist_ok=True)
    target = {"python": f"{sys.version_info.major}.{sys.version_info.minor}",
              "platform": platform.machine() + "-manylinux_2_28"}
    path.write_text(f"# target-python: {target['python']}\n"
                    f"# target-platform: {target['platform']}\n"
                    f"dtpe-fixture==1.0 --hash=sha256:{'0' * 64}\n")
    installed = [SimpleNamespace(metadata={"Name": "dtpe-fixture"}, version="1.0")]
    monkeypatch.setattr(dl.metadata, "distributions", lambda: installed)
    record = {"status": "hash_locked", "lock_name": path.name,
              "lock_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "target": target, "packages": {"dtpe-fixture": "1.0"},
              "byte_reproducible": False}
    return path, record, installed


@pytest.mark.skipif(sys.platform == "win32", reason="AppImage install is Linux-only")
def test_pinned_frontend_and_lock_status_enter_job_identity(rig, tmp_path, monkeypatch):
    wrapper, record = _pinned_install(tmp_path, monkeypatch)
    raw(rig)
    _, locked, _ = _dependency_lock(tmp_path, monkeypatch)
    rig.run(darktable_install=record, dependency_lock=locked)
    manifest = json.loads(next(rig.outputs.glob("*/" + MANIFEST_NAME)).read_bytes())
    recipe = manifest["job"]["payload"]["recipe"]
    assert recipe["darktable"]["install"]["source"] == "pinned_official_appimage"
    assert recipe["darktable"]["install"]["asset"]["sha256"] == record["appimage"]["sha256"]
    assert recipe["darktable"]["binary"]["name"] == wrapper.name
    assert recipe["dependency_lock"] == locked
    rig.run(darktable_install=record, dependency_lock=locked)
    assert len(rig.exported) == 1  # identical pinned recipe resumes
    rig.run(darktable_install=record,
            dependency_lock={"status": "unlocked_explicit", "byte_reproducible": False})
    rig.run()
    assert len(rig.exported) == 3  # unlocked and unverified-preinstalled are new versions
    sources = sorted(json.loads(path.read_bytes())["job"]["payload"]["recipe"]["darktable"]
                     ["install"]["source"] for path in rig.outputs.glob("*/" + MANIFEST_NAME))
    assert sources == ["pinned_official_appimage", "pinned_official_appimage",
                       "preinstalled_unverified"]


@pytest.mark.skipif(sys.platform == "win32", reason="AppImage install is Linux-only")
def test_frontend_drift_during_batch_never_publishes_completion(rig, tmp_path, monkeypatch):
    wrapper, record = _pinned_install(tmp_path, monkeypatch)
    raw(rig)
    cli = wrapper.parent / "squashfs-root" / "usr" / "bin" / "darktable-cli"
    rig.after_upload[0] = lambda path: path.name == "image.png" and cli.write_bytes(b"swapped")
    with pytest.raises(RuntimeError, match="failed image"):
        rig.run(darktable_install=record)
    assert MANIFEST_NAME not in rig.uploaded


def test_unknown_dependency_lock_status_is_rejected(rig):
    raw(rig)
    with pytest.raises(ValueError, match="dependency lock"):
        rig.run(dependency_lock={"status": "probably_fine"})
    assert rig.exported == []


def test_claimed_hash_lock_without_actual_lock_is_refused_before_export(rig):
    raw(rig)
    with pytest.raises(DependencyLockError):
        rig.run(dependency_lock={"status": "hash_locked"})
    assert rig.exported == [] and rig.uploaded == []


@pytest.mark.skipif(sys.platform == "win32", reason="the Colab dependency lock targets Linux")
def test_dependency_version_changed_between_install_and_batch_is_refused(rig, tmp_path, monkeypatch):
    raw(rig)
    _, record, installed = _dependency_lock(tmp_path, monkeypatch)
    installed[0].version = "2.0"
    with pytest.raises(DependencyLockError, match="installed"):
        rig.run(dependency_lock=record)
    assert rig.exported == [] and rig.uploaded == []


@pytest.mark.skipif(sys.platform == "win32", reason="the Colab dependency lock targets Linux")
@pytest.mark.parametrize("change", ["lock", "installed"])
def test_dependency_drift_during_upload_prevents_completion(rig, tmp_path, monkeypatch, change):
    raw(rig)
    path, record, installed = _dependency_lock(tmp_path, monkeypatch)
    def mutate(upload):
        if upload.name == "image.png":
            if change == "lock":
                path.write_text(path.read_text() + "# changed after installation\n")
            else:
                installed[0].version = "2.0"
    rig.after_upload[0] = mutate
    with pytest.raises(RuntimeError, match="failed image"):
        rig.run(dependency_lock=record)
    assert MANIFEST_NAME not in rig.uploaded


def test_environment_record_keeps_shadowed_copies_separate(tmp_path, monkeypatch):
    from importlib import metadata

    def site(name, project, version):
        info = tmp_path / name / f"{project}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {project}\n"
                                       f"Version: {version}\n")
        return metadata.PathDistribution(info)

    local, system = site("local", "numpy", "2.5.4"), site("system", "numpy", "1.26.4")
    monkeypatch.setattr(colab_native.metadata, "distributions", lambda: [system, local])
    monkeypatch.setattr(colab_native.sys, "path", [str(tmp_path / "local"),
                                                   str(tmp_path / "system")])
    record = colab_native.environment_record()
    assert record["packages"] == [["numpy", "2.5.4"]]
    assert record["shadowed_packages"] == [["numpy", "1.26.4"]]
    monkeypatch.setattr(colab_native.sys, "path", [str(tmp_path / "local")])
    with pytest.raises(ValueError, match="ambiguous installed distribution numpy"):
        colab_native.environment_record()
