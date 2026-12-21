"""Synthetic five-artifact completion/resume checks; no model or GPU execution."""

import hashlib
import shutil
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image

from rawglow import colab_jobs as jobs
from rawglow.local_jobs import LocalJobs


def _tiff(path, pixels, icc):
    tifffile.imwrite(path, pixels, photometric="rgb", metadata=None,
                     extratags=[(34675, "B", len(icc), icc, False)] if icc else [])


def _sidecar(directory, value):
    (directory / "image.json").write_bytes(jobs.canonical_bytes(value))


@pytest.fixture
def artifacts(tmp_path):
    from rawglow.core.float_color import srgb_profile_bytes

    from rawglow.model_lane import node_placement

    directory = tmp_path / "artifacts"
    directory.mkdir()
    icc = srgb_profile_bytes()
    native = (np.arange(4 * 6 * 3).reshape(4, 6, 3) * 509).astype(np.uint16)
    derivative = np.repeat(np.repeat(native, 2, axis=0), 2, axis=1)
    _tiff(directory / "image.tif", native, icc)
    _tiff(directory / "image-x2.tif", derivative, icc)
    Image.fromarray((native // 256).astype(np.uint8), "RGB").save(
        directory / "image.png", icc_profile=icc)
    events = [{"cat": "Node", "name": "conv_kernel_time", "ph": "X", "dur": 1,
               "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"}}]
    (directory / "image-x2-profile.json").write_bytes(jobs.canonical_bytes(events))
    config = {"scale": 2, "strength": 0.5, "backend": "cuda", "gpu": {"uuid": "synthetic"},
              "provider_options": {"device_id": "0"}}
    job = jobs.job_identity({"sha256": "a" * 64}, {"pipeline": {"upscale": config}})
    audit = {"scale": 2, "strength": 0.5, "shape": list(derivative.shape), "dtype": "uint16",
             "icc_sha256": hashlib.sha256(icc).hexdigest(),
             "output": jobs.file_record(directory / "image-x2.tif"),
             "profile": jobs.file_record(directory / "image-x2-profile.json"),
             "execution": {"backend": "cuda", "device_id": 0, "gpu": {"uuid": "synthetic"},
                           "placement": node_placement(events), "execution_events": 1,
                           "CPU_execution_events": 0, "unknown_execution_events": 0,
                           "all_execution_events_proven_allowed": True,
                           "runtime_precision_verified": False},
             "metadata": {"fixture": True}, "quality_approved": False}
    _sidecar(directory, {"upscale": audit})
    return SimpleNamespace(directory=directory, icc=icc, native=native, derivative=derivative,
                           job=job, audit=audit)


def _completion(fixture):
    return jobs.build_completion(fixture.job, fixture.directory,
                                 shape=fixture.native.shape, icc=fixture.icc)


def _remote(manifest):
    return [{"name": item["name"], "size": str(item["bytes"]), "sha256Checksum": item["sha256"]}
            for item in manifest["artifacts"]]


def test_default_triplet_schema_and_existing_artifact_bytes_are_unchanged(artifacts):
    fixture = artifacts
    job = jobs.job_identity({"sha256": "a" * 64}, {"pipeline": {}})
    before = [jobs.file_record(fixture.directory / name) for name in jobs.ARTIFACT_NAMES]
    manifest = jobs.build_completion(job, fixture.directory, shape=fixture.native.shape, icc=fixture.icc)
    assert jobs.ARTIFACT_NAMES == ("image.tif", "image.png", "image.json")
    assert jobs.artifact_names(job) == jobs.ARTIFACT_NAMES
    assert manifest == {"schema_version": 1, "job": job, "artifacts": before,
                        "master": {"shape": list(fixture.native.shape), "dtype": "uint16", "bits": 16,
                                   "icc_sha256": hashlib.sha256(fixture.icc).hexdigest()},
                        "transfer_complete": True, "quality_approved": False}
    assert before == [jobs.file_record(fixture.directory / name) for name in jobs.ARTIFACT_NAMES]


def test_upscale_completion_decodes_five_artifacts_and_keeps_native_master(artifacts):
    manifest = _completion(artifacts)
    assert manifest["schema_version"] == 2
    assert [item["name"] for item in manifest["artifacts"]] == list(jobs.artifact_names(artifacts.job))
    assert manifest["master"]["shape"] == [4, 6, 3]
    assert manifest["upscaled_master"] == {"shape": [8, 12, 3], "dtype": "uint16", "bits": 16,
                                           "icc_sha256": hashlib.sha256(artifacts.icc).hexdigest()}
    assert jobs.remote_completion_matches(manifest, artifacts.job, _remote(manifest))


@pytest.mark.parametrize("config", [None, False, [], {}, {"scale": True}, {"scale": 1},
                                    {"scale": 4}, {"scale": "2"}, {"scale": 2.0}, {"scale": 2},
                                    {"scale": 2, "strength": 1}, {"scale": 2, "strength": 1.5}])
def test_malformed_upscale_never_selects_a_native_skip(config, tmp_path):
    job = jobs.job_identity({}, {"pipeline": {"upscale": config}})
    with pytest.raises(ValueError, match="upscale"):
        jobs.artifact_names(job)
    assert not jobs.remote_completion_matches({}, job, [])
    assert not LocalJobs(tmp_path).complete(job)


@pytest.mark.parametrize("kind", ["shape", "u8", "icc", "truncated"])
def test_x2_readback_rejects_wrong_master_even_with_rebound_sidecar(artifacts, kind):
    path = artifacts.directory / "image-x2.tif"
    if kind == "truncated":
        content = path.read_bytes()
        path.write_bytes(content[:len(content) // 2])
    else:
        pixels = artifacts.derivative
        if kind == "shape":
            pixels = pixels[:, :-1]
        if kind == "u8":
            pixels = pixels.astype(np.uint8)
        _tiff(path, pixels, b"" if kind == "icc" else artifacts.icc)
    artifacts.audit["output"] = jobs.file_record(path)
    _sidecar(artifacts.directory, {"upscale": artifacts.audit})
    with pytest.raises((ValueError, tifffile.TiffFileError)):
        _completion(artifacts)


@pytest.mark.parametrize("events", [[], [{"cat": "Node", "name": "cpu_kernel_time",
                                          "args": {"provider": "CPUExecutionProvider", "op_name": "Conv"}}],
                                    [{"cat": "Node", "name": "unknown_kernel_time", "args": {"op_name": "Conv"}}],
                                    [{"cat": "Node", "name": "other_kernel_time",
                                      "args": {"provider": "UnregisteredProvider", "op_name": "Conv"}}],
                                    [{"cat": "Session", "name": "bad_kernel_time",
                                      "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"}}]])
def test_profile_must_prove_real_cuda_nodes_even_if_audit_claims_success(artifacts, events):
    path = artifacts.directory / "image-x2-profile.json"
    path.write_bytes(jobs.canonical_bytes(events))
    artifacts.audit["profile"] = jobs.file_record(path)
    _sidecar(artifacts.directory, {"upscale": artifacts.audit})
    with pytest.raises((ValueError, RuntimeError)):
        _completion(artifacts)


@pytest.mark.parametrize("key,value", [("strength", 0.7), ("shape", [8.0, 12, 3]),
                                      ("dtype", "uint8"), ("icc_sha256", "0" * 64),
                                      ("quality_approved", True), ("metadata", None),
                                      ("output", {}), ("profile", {})])
def test_sidecar_binds_recipe_and_real_output_profile_bytes(artifacts, key, value):
    artifacts.audit[key] = value
    _sidecar(artifacts.directory, {"upscale": artifacts.audit})
    with pytest.raises(ValueError, match="sidecar"):
        _completion(artifacts)


def test_audit_placement_must_match_actual_trace(artifacts):
    artifacts.audit["execution"]["placement"] = {"nodes_by_provider": {"CUDAExecutionProvider": 99}}
    _sidecar(artifacts.directory, {"upscale": artifacts.audit})
    with pytest.raises(ValueError, match="execution"):
        _completion(artifacts)


@pytest.mark.parametrize("key,value", [("device_id", 1), ("gpu", {"uuid": "other"}),
                                      ("backend", "cpu"), ("runtime_precision_verified", True),
                                      ("CPU_execution_events", 1),
                                      ("all_execution_events_proven_allowed", False)])
def test_execution_audit_cannot_change_frozen_device_or_claim_unproved_execution(artifacts, key, value):
    artifacts.audit["execution"][key] = value
    _sidecar(artifacts.directory, {"upscale": artifacts.audit})
    with pytest.raises(ValueError, match="execution"):
        _completion(artifacts)


@pytest.mark.parametrize("mutation", ["schema1", "triplet", "shape", "icc", "float_shape", "duplicate"])
def test_remote_sr_skip_requires_the_frozen_five_file_schema(artifacts, mutation):
    manifest = _completion(artifacts)
    remote = _remote(manifest)
    if mutation == "schema1":
        manifest["schema_version"] = 1
    elif mutation == "triplet":
        manifest["artifacts"] = manifest["artifacts"][:3]
    elif mutation == "shape":
        manifest["upscaled_master"]["shape"] = [4, 6, 3]
    elif mutation == "icc":
        manifest["upscaled_master"]["icc_sha256"] = "0" * 64
    elif mutation == "float_shape":
        manifest["upscaled_master"]["shape"] = [8.0, 12, 3]
    else:
        remote += [remote[-1]]
    assert not jobs.remote_completion_matches(manifest, artifacts.job, remote)


@pytest.mark.parametrize("name,mutation", [("image-x2.tif", "missing"),
                                         ("image-x2-profile.json", "corrupt"),
                                         ("image-x2-profile.json", "symlink")])
def test_local_sr_skip_never_accepts_missing_edited_or_linked_derivative(artifacts, tmp_path, name, mutation):
    store = LocalJobs(tmp_path / "jobs")
    assert store.supports_upscale is True
    manifest = _completion(artifacts)
    for artifact in jobs.artifact_names(artifacts.job):
        store.publish(artifacts.directory / artifact, artifacts.job)
    completion = artifacts.directory / jobs.MANIFEST_NAME
    completion.write_bytes(jobs.canonical_bytes(manifest))
    store.publish(completion, artifacts.job)
    assert store.complete(artifacts.job)
    target = store.folder(artifacts.job) / name
    if mutation == "corrupt":
        target.write_bytes(b"changed")
    else:
        target.unlink()
        if mutation == "symlink":
            target.symlink_to(artifacts.directory / name)
    assert not store.complete(artifacts.job)


@pytest.mark.parametrize("mutate_profile", [False, True])
def test_batch_publishes_all_five_before_marker_and_rechecks_uploaded_bytes(artifacts, tmp_path, mutate_profile):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "a.ARW").write_bytes(b"synthetic RAW; never decoded")
    store, uploaded, processed = LocalJobs(tmp_path / "jobs"), [], []

    def develop(source, destination, source_sha):
        shutil.copyfile(artifacts.directory / "image.tif", destination)
        return SimpleNamespace(shape=artifacts.native.shape, verify=lambda _: None)

    def process(source, destination, context, pipeline):
        processed.append(source)
        for name in jobs.artifact_names(artifacts.job):
            shutil.copyfile(artifacts.directory / name, destination.parent / name)
        return artifacts.icc

    def publish(path, job):
        uploaded.append(path.name)
        store.publish(path, job)
        if mutate_profile and path.name == "image-x2-profile.json":
            path.write_bytes(path.read_bytes() + b" ")

    params = {"input_dir": inputs, "output_dir": tmp_path / "attempts",
              "recipe": deepcopy(artifacts.job["payload"]["recipe"]), "develop": develop,
              "process": process, "remote_complete": store.complete, "publish": publish,
              "verify_recipe": lambda _: None, "emit": lambda _: None}
    if mutate_profile:
        with pytest.raises(RuntimeError, match="failed image"):
            jobs.run_batch(**params)
        assert uploaded == list(jobs.artifact_names(artifacts.job))
    else:
        result = jobs.run_batch(**params)
        assert len(result["completed"]) == 1
        assert uploaded == [*jobs.artifact_names(artifacts.job), jobs.MANIFEST_NAME]
        assert jobs.run_batch(**params)["completed"] == result["completed"]
        assert len(processed) == 1
