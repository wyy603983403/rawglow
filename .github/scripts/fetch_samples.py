"""Download RAW samples for the online checks; use a backup while their site is down.

usage: fetch_samples.py OUT_DIR [NAME ...]      (all of .github/cameras/samples.txt by default)

Every file is checked against its pinned SHA-256. The backup is used only if the sample
site cannot be reached or answers with a server error. A wrong checksum or a removed file
(4xx) is an error: a backup must not hide it. A backup is saved under the sample's name,
and OUT_DIR/../sources.json says which files were replaced or, without a backup, left out.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

CAMERAS = Path(__file__).resolve().parents[1] / "cameras"
# curl: cannot resolve, cannot connect, partial file, timeout, TLS, empty reply, send, receive
UNREACHABLE = {6, 7, 18, 28, 35, 52, 55, 56}


class Unreachable(Exception):
    pass


def table(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.split("|")[0]: line.split("|") for line in lines if line and not line.startswith("#")}


def download(url, sha256, target):
    """Fetch one file or raise: Unreachable for an outage, SystemExit for anything else."""
    done = subprocess.run(
        ["curl", "-sSL", "--connect-timeout", "20", "--max-time", "600", "--retry", "2",
         "-A", "rawglow-ci", "-w", "%{http_code}", "-o", str(target), url],
        stdout=subprocess.PIPE, text=True, check=False)
    status = int(done.stdout[-3:]) if done.stdout[-3:].isdigit() else 0
    if done.returncode in UNREACHABLE or status >= 500:
        target.unlink(missing_ok=True)
        raise Unreachable(f"curl exit {done.returncode}, HTTP {status}")
    if done.returncode or status != 200:
        raise SystemExit(f"{url}: curl exit {done.returncode}, HTTP {status}")
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != sha256:
        raise SystemExit(f"{url}: SHA-256 is {actual}, expected {sha256}")


def main(out, names):
    samples, backups = table(CAMERAS / "samples.txt"), table(CAMERAS / "backups.txt")
    out.mkdir(parents=True, exist_ok=True)
    sources, outage = {}, None
    for name in names or samples:
        _, sha256, url = samples[name][:3]
        if outage is None:  # after one outage do not wait for the same site again
            try:
                download(url, sha256, out / name)
                print(f"{name}: ok", flush=True)
                continue
            except Unreachable as exc:
                outage = str(exc)
                print(f"::warning::the sample site cannot be reached ({outage}); using backup samples",
                      flush=True)
        if name not in backups:
            if names:
                raise SystemExit(f"{name}: no backup")
            sources[name] = {"status": "left_out"}
            print(f"::warning::{name} is not tested: no backup", flush=True)
            continue
        _, original, sha256, url = backups[name][:4]
        try:
            download(url, sha256, out / name)
        except Unreachable as exc:
            raise SystemExit(f"{name}: the backup cannot be reached either ({exc})") from None
        sources[name] = {"status": "backup", "file": original}
        print(f"{name}: ok, backup {original}", flush=True)
    (out.parent / "sources.json").write_text(json.dumps(sources, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
