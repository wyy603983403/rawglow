import copy
import hashlib
import json
import sqlite3
import struct

from rawglow import lens_correction
import pytest

from rawglow import colab_native
from rawglow import native_profiled_denoise as denoise
from rawglow.colab_jobs import job_identity
from tests.test_look_lane import look_rig, raw, rig  # noqa: F401

CATALOG = {"version": 0, "noiseprofiles": [{"maker": "Fixture", "models": [
    {"model": "Camera", "profiles": [
        {"name": "ISO 1600", "iso": 1600, "a": [.0002] * 3, "b": [.00001] * 3},
        {"name": "ISO 3200", "iso": 3200, "a": [.0004] * 3, "b": [.00002] * 3},
    ]},
]}]}


def test_selects_threshold_strength_and_camera_profile():
    make = {"make": "Fixture", "model": "Camera"}
    assert denoise.high_iso({"iso": 1599}) is None
    for missing in ({}, {"iso": None}, {"iso": 0}, {"iso": float("nan")}, {"iso": "1600"}, {"iso": True}):
        with pytest.raises(ValueError, match="ISO is missing or invalid"):
            denoise.high_iso(missing)
    assert denoise.high_iso({"iso": 1600}) == 1600
    data, blob = denoise.plan(make, 1600, CATALOG, "e" * 64)
    assert data["profile_kind"] == "exact"
    assert data["mode"] == "wavelets_y0u0v0"
    assert data["controls"]["strength"] == 1.0
    assert data["parameters_sha256"] == hashlib.sha256(blob).hexdigest()
    assert len(blob) == 416 and struct.unpack_from("<f", blob, 32)[0] == -1.
    middle, _ = denoise.plan(make, 2400, CATALOG, "e" * 64)
    assert middle["profile_kind"] == "interpolated"
    assert middle["camera_profile"]["a"] == pytest.approx([.0003] * 3)


def test_native_history_and_log(tmp_path):
    path = tmp_path / "private.db"
    _, blob = denoise.plan({"make": "Fixture", "model": "Camera"}, 1600, CATALOG, "d" * 64)
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE images (id, history_end);
            INSERT INTO images VALUES (1, 1);
            CREATE TABLE history (imgid,num,module,operation,op_params,enabled,
            blendop_params,blendop_version,multi_priority,multi_name,multi_name_hand_edited);""")
        db.execute("INSERT INTO history VALUES (1,0,7,'exposure',?,1,?,14,0,'',0)", (b"exp", bytes(420)))
    denoise.insert_history(path, blob)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT history_end FROM images").fetchone() == (2,)
        assert db.execute("SELECT module,op_params,enabled FROM history WHERE operation='denoiseprofile'").fetchone() \
            == (12, blob, 1)
    with pytest.raises(ValueError, match="unexpected private denoise history"):
        denoise.insert_history(path, blob)

    log = "[history] successfully loaded module denoiseprofile from history\n"
    log += "blendop v. 14: version ok params ok\nparams v. 12: version ok params ok\n"
    log += "pipe starting CPU [export]\n"
    for stage in ("rawprepare", "demosaic", "denoiseprofile", "colorin", "colorout"):
        log += f"process CPU [export] {stage} example\n[export] processed `{stage}' on CPU\n"
    log += "pipe finished CPU [export]\n[export_job] exported to example"
    assert denoise.verify_export(log)["status"] == "verified_cpu_export"
    with pytest.raises(ValueError, match="could not be verified"):
        denoise.verify_export(log.replace("processed `denoiseprofile'", "processed `bypass'"))


def test_low_iso_has_identical_recipe_and_master_while_high_iso_records_settings(
        look_rig, monkeypatch):  # noqa: F811
    raw(look_rig)
    look_rig.run_look()
    master = next(look_rig.outputs.glob("*/image.tif"))
    baseline = master.read_bytes()
    baseline_manifest = json.loads(master.with_name("completion.json").read_bytes())
    reads = []

    def lookup(path):
        reads.append(path)
        return CATALOG, "f" * 64

    monkeypatch.setattr(denoise, "catalog_path", lambda *_: "synthetic")
    monkeypatch.setattr(denoise, "read_catalog", lookup)
    monkeypatch.setattr(lens_correction, "read_exif", lambda *_: {"iso": 1599, "make": "Fixture", "model": "Camera"})
    report = look_rig.run_look()
    assert report["completed"] == [baseline_manifest["job"]["id"]]
    assert master.read_bytes() == baseline
    assert not reads

    monkeypatch.setattr(lens_correction, "read_exif", lambda *_: {"iso": 1600, "make": "Fixture", "model": "Camera"})
    export = colab_native.export_lens_corrected

    def traced(*args, profiled_denoise, **kwargs):
        result = export(*args, **kwargs)
        assert len(profiled_denoise) == 416
        return {**result, "profiled_denoise": {"status": "verified_cpu_export"}}

    monkeypatch.setattr(colab_native, "export_lens_corrected", traced)
    high_id, = look_rig.run_look()["completed"]
    assert high_id != baseline_manifest["job"]["id"] and reads == ["synthetic"]
    jobs = (json.loads(path.read_bytes())["job"] for path in look_rig.outputs.glob("*/completion.json"))
    high_job = next(job for job in jobs if job["id"] == high_id)
    recipe = copy.deepcopy(high_job["payload"]["recipe"])
    plan = recipe["pipeline"].pop("profiled_denoise")
    assert plan["iso"] == 1600
    assert job_identity(high_job["payload"]["source"], recipe)["id"] == baseline_manifest["job"]["id"]
    records = [json.loads(path.read_bytes()) for path in look_rig.outputs.glob("*/image.json")]
    matching = [row["profiled_denoise"] for row in records if "profiled_denoise" in row]
    assert matching == [{**plan, "status": "verified_cpu_export"}]
