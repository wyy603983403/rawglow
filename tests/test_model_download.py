from __future__ import annotations

import hashlib
import io

import pytest

from rawglow import model_download as md
from rawglow.cli import main


def _fake(payloads, calls=None):
    def opener(url, timeout):
        if calls is not None:
            calls.append(url)
        return io.BytesIO(payloads[url])
    return opener


def _plan_with(monkeypatch, files):
    items = [{"path": path, "url": f"https://example.invalid/{path}",
              "sha256": hashlib.sha256(data).hexdigest()} for path, data in files.items()]
    monkeypatch.setattr(md, "plan", lambda scene=True: items)
    return {item["url"]: files[item["path"]] for item in items}


def test_plan_pins_every_url_to_a_digest_and_scene_is_optional():
    full, light = md.plan(scene=True), md.plan(scene=False)
    assert len(light) == 2 and len(full) == 2 + len(md.oneformer.FILES)
    for item in full:
        assert item["url"].startswith("https://") and len(item["sha256"]) == 64
    scene = [item for item in full if item["path"].startswith("oneformer/")]
    assert all(md.oneformer.REVISION in item["url"] or md.oneformer.CLASS_REVISION in item["url"]
               for item in scene)


def test_download_verifies_then_keeps_existing_files(tmp_path, monkeypatch):
    payloads = _plan_with(monkeypatch, {"a.onnx": b"alpha", "dir/b.bin": b"beta"})
    calls = []
    report = md.download_models(tmp_path, opener=_fake(payloads, calls), emit=lambda line: None)
    assert report == {"a.onnx": "downloaded", "dir/b.bin": "downloaded"}
    assert (tmp_path / "dir/b.bin").read_bytes() == b"beta"
    again = md.download_models(tmp_path, opener=_fake(payloads, calls), emit=lambda line: None)
    assert set(again.values()) == {"present"} and len(calls) == 2


def test_wrong_bytes_never_land_and_leave_no_temp_file(tmp_path, monkeypatch):
    payloads = _plan_with(monkeypatch, {"a.onnx": b"alpha"})
    bad = {url: b"tampered" for url in payloads}
    with pytest.raises(md.ModelDownloadError, match="SHA-256 mismatch"):
        md.download_models(tmp_path, opener=_fake(bad), emit=lambda line: None)
    assert list(tmp_path.iterdir()) == []


def test_existing_different_file_is_not_overwritten(tmp_path, monkeypatch):
    payloads = _plan_with(monkeypatch, {"a.onnx": b"alpha"})
    (tmp_path / "a.onnx").write_bytes(b"mine")
    with pytest.raises(md.ModelDownloadError, match="not overwriting"):
        md.download_models(tmp_path, opener=_fake(payloads), emit=lambda line: None)
    assert (tmp_path / "a.onnx").read_bytes() == b"mine"


def test_cli_reports_network_errors(tmp_path, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise OSError("offline")
    monkeypatch.setattr(md, "download_models", fail)
    assert main(["models", "download", str(tmp_path)]) == 1
    assert "download failed" in capsys.readouterr().err
