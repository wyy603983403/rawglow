"""The online checks may use backup samples during an outage, but never to hide a real error."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"
spec = importlib.util.spec_from_file_location("fetch_samples", SCRIPTS / "fetch_samples.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


@pytest.fixture
def web(tmp_path, monkeypatch):
    """Two samples on 'main', one with a backup on 'spare'; answers[url] = (curl exit, HTTP, body)."""
    def sha(body):
        return hashlib.sha256(body).hexdigest()

    (tmp_path / "samples.txt").write_text(f"# c\na.ARW|{sha(b'a')}|main/a\nb.PEF|{sha(b'b')}|main/b\n")
    (tmp_path / "backups.txt").write_text(f"a.ARW|other.ARW|{sha(b'spare')}|spare/a|someone|thread\n")
    answers = {"main/a": (0, 200, b"a"), "main/b": (0, 200, b"b"), "spare/a": (0, 200, b"spare")}
    asked = []

    def run(command, **_):
        url, target = command[-1], Path(command[command.index("-o") + 1])
        asked.append(url)
        code, status, body = answers[url]
        target.write_bytes(body)
        return subprocess.CompletedProcess(command, code, stdout=f"{status:03d}")

    monkeypatch.setattr(fetch, "CAMERAS", tmp_path)
    monkeypatch.setattr(fetch.subprocess, "run", run)
    return answers, asked, tmp_path / "work" / "raw"


def test_the_normal_samples_are_used_while_their_site_works(web):
    _, asked, out = web
    fetch.main(out, [])
    assert asked == ["main/a", "main/b"] and (out / "a.ARW").read_bytes() == b"a"
    assert json.loads((out.parent / "sources.json").read_text()) == {}


@pytest.mark.parametrize("answer", [(28, 0, b""), (7, 0, b""), (0, 503, b"busy")])
def test_an_outage_uses_the_backup_and_names_what_is_left_out(web, answer):
    answers, asked, out = web
    answers["main/a"] = answer
    fetch.main(out, [])
    assert asked == ["main/a", "spare/a"]  # the dead site is asked once
    assert (out / "a.ARW").read_bytes() == b"spare" and not (out / "b.PEF").exists()
    assert json.loads((out.parent / "sources.json").read_text()) == {
        "a.ARW": {"status": "backup", "file": "other.ARW"}, "b.PEF": {"status": "left_out"}}


@pytest.mark.parametrize("answer", [(0, 200, b"changed"), (0, 404, b"gone")])
def test_a_changed_or_removed_sample_is_an_error_not_an_outage(web, answer):
    answers, asked, out = web
    answers["main/a"] = answer
    with pytest.raises(SystemExit):
        fetch.main(out, [])
    assert asked == ["main/a"]


def test_a_bad_backup_or_a_named_sample_without_one_fails(web):
    answers, _, out = web
    answers["main/a"] = answers["main/b"] = (28, 0, b"")
    with pytest.raises(SystemExit, match="no backup"):
        fetch.main(out, ["b.PEF"])
    answers["spare/a"] = (0, 200, b"changed")
    with pytest.raises(SystemExit, match="SHA-256"):
        fetch.main(out, ["a.ARW"])
    answers["spare/a"] = (28, 0, b"")
    with pytest.raises(SystemExit, match="either"):
        fetch.main(out, ["a.ARW"])


def test_every_backup_replaces_a_known_sample_of_the_same_format():
    folder = SCRIPTS.parent / "cameras"
    samples, backups = fetch.table(folder / "samples.txt"), fetch.table(folder / "backups.txt")
    assert set(samples) - set(backups) == {"pentax-k3m3.PEF"} and set(backups) <= set(samples)
    for name, (_, original, sha256, url, *_) in backups.items():
        assert Path(name).suffix.lower() == Path(original).suffix.lower()
        assert len(sha256) == 64 and url.startswith("https://")


def test_the_report_says_what_was_replaced_and_still_fails_on_a_real_failure(tmp_path):
    (tmp_path / "samples.txt").write_text("a.ARW|x|u\nb.PEF|x|u\n")
    (tmp_path / "sources.json").write_text(json.dumps(
        {"a.ARW": {"status": "backup", "file": "other.ARW"}, "b.PEF": {"status": "left_out"}}))
    job = tmp_path / "jobs" / "1"
    job.mkdir(parents=True)
    (job / "image.json").write_text('{"source": "a.ARW"}')

    def report(log):
        (tmp_path / "log.txt").write_text(log)
        return subprocess.run([sys.executable, str(SCRIPTS / "camera_report.py"), *(
            str(tmp_path / name) for name in ("log.txt", "jobs", "samples.txt", "sources.json"))],
            capture_output=True, text=True, check=False)

    good = report("")
    assert good.returncode == 0, good.stderr
    assert "| b.PEF | not tested |" in good.stdout and "a.ARW (other.ARW)" in good.stdout
    assert report("[failed] a.ARW: broken\n").returncode == 1
