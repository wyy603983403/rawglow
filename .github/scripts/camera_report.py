"""Summarise a multi-camera look run: one row per sample, failures first."""

import json
import re
import sys
from pathlib import Path

log, jobs, samples = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
entries = [line.split("|") for line in samples.read_text().splitlines()
           if line and not line.startswith("#")]
names = [entry[0] for entry in entries]
known = {entry[0] for entry in entries if entry[3:] == ["known-unsupported"]}
sources = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else {}  # see fetch_samples.py
failures = dict(re.findall(r"^\[failed\] (\S+): (.*)$", log.read_text(), re.M))


def statuses(value, prefix=""):
    if isinstance(value, dict):
        if isinstance(value.get("status"), str):
            yield prefix.rstrip("."), value["status"]
        for key, item in value.items():
            if isinstance(item, dict):
                yield from statuses(item, f"{prefix}{key}.")


done = {}
for record in jobs.rglob("image.json"):
    data = json.loads(record.read_text())
    text = json.dumps(data)
    name = next((n for n in names if n in text), record.parent.name)
    tif = record.with_name("image.tif")
    done[name] = (tif.stat().st_size if tif.exists() else 0, dict(statuses(data)))

rows = ["| sample | result | TIFF MB | step statuses |", "|---|---|---|---|"]
left_out = {name for name, source in sources.items() if source["status"] == "left_out"}
for name in names:
    if name in left_out:
        rows.append(f"| {name} | not tested | | the sample site is down and there is no backup |")
    elif name in failures:
        label = "known unsupported" if name in known else "FAILED"
        rows.append(f"| {name} | {label} | | {failures[name][:300]} |")
    elif name in done:
        size, steps = done[name]
        detail = ", ".join(f"{k}={v}" for k, v in sorted(steps.items()))
        rows.append(f"| {name} | ok | {size / 1e6:.0f} | {detail[:400]} |")
    else:
        rows.append(f"| {name} | missing | | |")
backups = [f"{name} ({source['file']})" for name, source in sources.items() if source["status"] == "backup"]
if backups:
    rows += ["", "The sample site was down. Backup photos were used for: " + ", ".join(backups) + "."]
print("\n".join(rows))
unexpected = (set(failures) - known) | (set(names) - set(done) - set(failures) - left_out)
sys.exit(1 if unexpected else 0)
