"""Local-disk job store with the same completion rules as the Drive store.

Each job publishes into ``<root>/job-<id>/``. A job only counts as complete when
its ``completion.json`` matches the job and the bytes of every artifact on disk,
so a partial or edited folder never authorizes a resume skip. Completion is
transfer evidence, not photographic approval.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from .colab_jobs import (
    MANIFEST_NAME,
    artifact_names,
    file_record,
    remote_completion_matches,
    safe_component,
)

MANIFEST_LIMIT = 4 * 1024 * 1024


class LocalJobs:
    supports_upscale = True

    def __init__(self, root):
        self.root = Path(root)

    def folder(self, job) -> Path:
        return self.root / ("job-" + job["id"])

    def publish(self, path, job) -> None:
        """Hard-link (or copy across filesystems) and replace atomically."""
        path = Path(path)
        folder = self.folder(job)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / safe_component(path.name)
        temporary = folder / f".partial-{uuid.uuid4().hex}"
        try:
            try:
                os.link(path, temporary)
            except OSError:
                shutil.copyfile(path, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def complete(self, job) -> bool:
        folder = self.folder(job)
        manifest_path = folder / MANIFEST_NAME
        if folder.is_symlink() or not folder.is_dir():
            return False
        try:
            artifacts = artifact_names(job)
        except (TypeError, ValueError):
            return False
        names = (*artifacts, MANIFEST_NAME)
        if any((folder / name).is_symlink() or not (folder / name).is_file() for name in names):
            return False
        if not 0 < manifest_path.stat().st_size <= MANIFEST_LIMIT:
            return False
        try:
            manifest = json.loads(manifest_path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        files = []
        try:
            for name in artifacts:
                record = file_record(folder / name)
                files.append({"name": record["name"], "size": record["bytes"],
                              "sha256Checksum": record["sha256"]})
        except (OSError, ValueError):
            return False
        return remote_completion_matches(manifest, job, files)
