"""Content-bound Colab jobs; completion is transfer evidence, not photo approval.

No Drive authentication, downloads, model inference or production defaults are
changed on import. The notebook supplies its IO boundaries explicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

RAW_SUFFIXES = {".arw", ".cr2", ".cr3", ".dng", ".nef", ".raf", ".orf", ".rw2",
                ".pef", ".srw", ".x3f"}
ARTIFACT_NAMES = ("image.tif", "image.png", "image.json")
UPSCALE_ARTIFACT_NAMES = ("image-x2.tif", "image-x2-profile.json")
MANIFEST_NAME = "completion.json"


def canonical_bytes(value) -> bytes:
    """Reject ambiguous keys, non-JSON objects and non-finite recipe values."""
    def validate(item):
        if type(item) in (str, bool, int) or item is None:
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                validate(child)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                validate(child)
            return
        raise ValueError("recipe must contain finite, unambiguous JSON values")

    validate(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def safe_component(name: str) -> str:
    if (not isinstance(name, str) or name in ("", ".", "..")
            or any(char in name for char in ("/", "\\"))
            or any(ord(char) < 32 or ord(char) == 127 for char in name)):
        raise ValueError("unsafe Drive filename")
    return name


def file_record(path: Path) -> dict:
    """Hash in one streaming pass and reject symlinks or a changing file."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("ordinary file required")
    before = path.stat()
    if before.st_size < 1:
        raise ValueError("empty file cannot be a completed artifact")
    sha, md5 = hashlib.sha256(), hashlib.md5()  # Drive's transfer checksum, not authentication.
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
    after = path.stat()
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or path.is_symlink()):
        raise ValueError("file changed during checksum calculation")
    return {"name": safe_component(path.name), "bytes": before.st_size,
            "sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def job_identity(source: dict, recipe: dict) -> dict:
    """Recipe includes code, actual environment, model hashes and all parameters."""
    payload = json.loads(canonical_bytes({"schema_version": 1, "source": source,
                                         "recipe": recipe}))
    return {"id": hashlib.sha256(canonical_bytes(payload)).hexdigest(), "payload": payload}


def _upscale_config(job: dict) -> dict | None:
    try:
        recipe = job["payload"]["recipe"]
        if type(recipe) is not dict:
            raise ValueError
        pipeline = recipe.get("pipeline", {})
        if type(pipeline) is not dict:
            raise ValueError
        if "upscale" not in pipeline:
            return None
        config = pipeline["upscale"]
        if type(config) is not dict or type(config.get("scale")) is not int or config["scale"] != 2:
            raise ValueError
        strength = config.get("strength")
        if type(strength) is not float or not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError
        return config
    except (KeyError, TypeError, ValueError):
        raise ValueError("frozen job requires a valid pipeline upscale scale-2 configuration") from None


def artifact_names(job: dict) -> tuple[str, ...]:
    """Derive required artifacts from the frozen job, never from its completion marker."""
    return ARTIFACT_NAMES if _upscale_config(job) is None else ARTIFACT_NAMES + UPSCALE_ARTIFACT_NAMES


def matching_transfer(record: dict, remote: dict) -> bool:
    """Require Drive byte count and a content checksum, never filenames alone.

    Prefer SHA256 when supplied by Drive. MD5 is only an accidental-transfer
    integrity fallback, not cryptographic authenticity or upstream provenance.
    """
    if remote.get("name") != record["name"] or str(remote.get("size")) != str(record["bytes"]):
        return False
    if remote.get("sha256Checksum"):
        return remote["sha256Checksum"] == record["sha256"]
    return bool(remote.get("md5Checksum") and remote["md5Checksum"] == record["md5"])


def build_completion(job: dict, directory: Path, *, shape: tuple, icc: bytes, look_timing=None) -> dict:
    """Read back actual native uint16 RGB/ICC master and decodable PNG/JSON."""
    import numpy as np
    import tifffile
    from PIL import Image

    from rawglow.core.float_color import validate_rgb_profile

    if len(shape) != 3 or shape[2] != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("native RGB shape required")
    validate_rgb_profile(icc)
    names = artifact_names(job)
    before = [file_record(directory / name) for name in names]
    with tifffile.TiffFile(directory / "image.tif") as image:
        if len(image.pages) != 1:
            raise ValueError("single-page native TIFF required")
        page = image.pages[0]
        tag = page.tags.get(34675)
        if (page.shape != shape or page.dtype != np.dtype("uint16") or page.photometric != 2
                or page.planarconfig != 1 or tag is None or bytes(tag.value) != icc):
            raise ValueError("TIFF dimensions/bit depth/RGB/ICC do not match developed source")
        # Decoding detects truncated image payloads; metadata alone is insufficient.
        pixels = page.asarray()
        del pixels
    with Image.open(directory / "image.png") as preview:
        if preview.format != "PNG" or preview.size != (shape[1], shape[0]):
            raise ValueError("PNG dimensions do not match native master")
        preview.verify()
    sidecar = json.loads((directory / "image.json").read_text(encoding="utf-8"))
    if not isinstance(sidecar, dict):
        raise TypeError("pipeline JSON must be an object")
    if names != ARTIFACT_NAMES:
        _verify_upscaled_master(job, directory, shape, icc, sidecar, before)
    if before != [file_record(directory / name) for name in names]:
        raise ValueError("output changed during read-back verification")
    if look_timing is not None:
        audit = sidecar.get("look_audit")
        stages = audit.get("stage_seconds") if isinstance(audit, dict) else None
        if stages is not None:
            develop_seconds, verification_started = look_timing
            stages.update(develop=develop_seconds, verify=perf_counter() - verification_started)
            path = directory / "image.json"
            path.write_bytes(canonical_bytes(sidecar))
            before[names.index(path.name)] = file_record(path)
    completion = {"schema_version": 1 if names == ARTIFACT_NAMES else 2,
                  "job": job, "artifacts": before,
                  "master": {"shape": list(shape), "dtype": "uint16", "bits": 16,
                             "icc_sha256": hashlib.sha256(icc).hexdigest()},
                  "transfer_complete": True, "quality_approved": False}
    if names != ARTIFACT_NAMES:
        completion["upscaled_master"] = {
            "shape": [shape[0] * 2, shape[1] * 2, 3], "dtype": "uint16", "bits": 16,
            "icc_sha256": hashlib.sha256(icc).hexdigest()}
    return completion


def _verify_upscaled_master(job, directory, shape, icc, sidecar, records):
    """Decode the derivative and bind its sidecar to the actual strict CUDA trace."""
    import numpy as np
    import tifffile

    from .upscale import profile_evidence

    expected_shape = [shape[0] * 2, shape[1] * 2, 3]
    with tifffile.TiffFile(directory / "image-x2.tif") as image:
        if len(image.pages) != 1:
            raise ValueError("single-page x2 TIFF required")
        page = image.pages[0]
        tag = page.tags.get(34675)
        if (list(page.shape) != expected_shape or page.dtype != np.dtype("uint16")
                or page.photometric != 2 or page.planarconfig != 1
                or tag is None or bytes(tag.value) != icc):
            raise ValueError("x2 TIFF dimensions/bit depth/RGB/ICC do not match native master")
        pixels = page.asarray()
        del pixels
    config = _upscale_config(job)
    strength, audit = config.get("strength"), sidecar.get("upscale")
    icc_sha = hashlib.sha256(icc).hexdigest()
    actual = {record["name"]: record for record in records}
    if (type(strength) is not float or not math.isfinite(strength) or not 0 <= strength <= 1
            or type(audit) is not dict or type(audit.get("scale")) is not int or audit["scale"] != 2
            or type(audit.get("strength")) is not float or audit["strength"] != strength
            or type(audit.get("shape")) is not list
            or any(type(n) is not int for n in audit["shape"])
            or audit["shape"] != expected_shape or audit.get("dtype") != "uint16"
            or audit.get("icc_sha256") != icc_sha or audit.get("quality_approved") is not False
            or type(audit.get("metadata")) is not dict
            or audit.get("output") != actual["image-x2.tif"]
            or audit.get("profile") != actual["image-x2-profile.json"]):
        raise ValueError("upscale sidecar does not bind the frozen recipe and actual x2/profile bytes")
    canonical_bytes(audit)
    evidence = profile_evidence(directory / "image-x2-profile.json")
    execution = audit.get("execution")
    options = config.get("provider_options")
    if (type(execution) is not dict or execution.get("backend") != "cuda"
            or type(execution.get("device_id")) is not int or execution["device_id"] < 0
            or type(execution.get("gpu")) is not dict or not execution["gpu"]
            or execution.get("runtime_precision_verified") is not False
            or evidence.get("profile") != actual["image-x2-profile.json"]
            or any(canonical_bytes(execution.get(key)) != canonical_bytes(evidence.get(key)) for key in (
                "placement", "execution_events", "CPU_execution_events", "unknown_execution_events",
                "all_execution_events_proven_allowed"))
            or execution.get("all_execution_events_proven_allowed") is not True
            or execution.get("CPU_execution_events") != 0
            or execution.get("unknown_execution_events") != 0
            or ("provider_options" in config and (type(options) is not dict or
                str(execution["device_id"]) != options.get("device_id")))
            or any(key in config and execution.get(key) != config[key] for key in ("device_id", "gpu"))):
        raise ValueError("upscale execution does not match the actual strict CUDA profile")


def remote_completion_matches(manifest: dict, job: dict, remote_files: list[dict]) -> bool:
    """Malformed or incomplete evidence never authorizes a resume skip."""
    try:
        names = artifact_names(job)
    except (TypeError, ValueError):
        return False
    upscaled = names != ARTIFACT_NAMES
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != (2 if upscaled else 1)
            or manifest.get("job") != job or manifest.get("transfer_complete") is not True
            or manifest.get("quality_approved") is not False):
        return False
    records = manifest.get("artifacts")
    if (not isinstance(records, list) or len(records) != len(names)
            or any(not isinstance(record, dict) for record in records)
            or [record.get("name") for record in records] != list(names)):
        return False
    master = manifest.get("master")
    if (not isinstance(master, dict) or master.get("dtype") != "uint16" or master.get("bits") != 16
            or not isinstance(master.get("shape"), list) or len(master["shape"]) != 3
            or master["shape"][2] != 3
            or any(type(n) is not int or n < 1 for n in master["shape"])
            or not _hex_digest(master.get("icc_sha256"), 64)):
        return False
    if upscaled:
        derivative = manifest.get("upscaled_master")
        if (type(manifest["schema_version"]) is not int or type(master["bits"]) is not int
                or not isinstance(derivative, dict) or derivative.get("dtype") != "uint16"
                or type(derivative.get("bits")) is not int or derivative["bits"] != 16
                or type(derivative.get("shape")) is not list
                or any(type(n) is not int for n in derivative["shape"])
                or derivative.get("shape") != [master["shape"][0] * 2, master["shape"][1] * 2, 3]
                or derivative.get("icc_sha256") != master["icc_sha256"]):
            return False
    for record in records:
        if (type(record.get("bytes")) is not int or record["bytes"] < 1
                or not _hex_digest(record.get("sha256"), 64)
                or not _hex_digest(record.get("md5"), 32)):
            return False
        matches = [item for item in remote_files if item.get("name") == record["name"]]
        if len(matches) != 1 or not matching_transfer(record, matches[0]):
            return False
    return True


def _hex_digest(value, length):
    return (isinstance(value, str) and len(value) == length
            and all(char in "0123456789abcdef" for char in value))


def run_batch(*, input_dir: Path, output_dir: Path, recipe: dict, develop, process,
              remote_complete, publish, verify_recipe, emit=print, recipe_for_source=None) -> dict:
    """Non-destructive per-job attempts; verified completion manifest uploads last.

    IO callbacks are explicit. A failed image does not starve later images, but
    the batch raises at the end. Interrupted uploads lack a valid completion
    marker. Prior local attempts and remote recipe versions remain intact.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if (input_dir.resolve() == output_dir.resolve()
            or input_dir.resolve() in output_dir.resolve().parents
            or output_dir.resolve() in input_dir.resolve().parents):
        raise ValueError("input and output trees must be separate")
    recipe_bytes = canonical_bytes(recipe)
    recipe = json.loads(recipe_bytes)

    def check_recipe():
        if canonical_bytes(recipe) != recipe_bytes:
            raise ValueError("processing recipe mutated during batch")
        verify_recipe(recipe)
    inputs = sorted(path for path in input_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in RAW_SUFFIXES)
    if not inputs:
        raise FileNotFoundError("no RAW inputs found")
    if any(path.is_symlink() or input_dir.resolve() not in path.resolve().parents for path in inputs):
        raise ValueError("RAW inputs must be ordinary files within the input tree")
    output_dir.mkdir(parents=True, exist_ok=True)
    completed, failed = [], []
    for source in inputs:
        attempt = None
        try:
            check_recipe()
            record = file_record(source)
            record["relative_name"] = source.relative_to(input_dir).as_posix()
            selected = recipe if recipe_for_source is None else recipe_for_source(source, recipe)
            job = job_identity(record, selected)
            names = artifact_names(job)
            if remote_complete(job):
                # Source may have changed while querying Drive.
                if file_record(source)["sha256"] != record["sha256"]:
                    raise ValueError("source changed during resume verification")
                emit(f"[skip] {source.name}: verified transfer")
                completed.append(job["id"])
                continue
            attempt = Path(tempfile.mkdtemp(prefix=job["id"] + "-", dir=output_dir))
            emit(f"[run] {source.name}: {job['id'][:12]}")
            with tempfile.TemporaryDirectory(prefix="develop-", dir=attempt) as temporary:
                developed = Path(temporary) / "source.tif"
                develop_started = perf_counter()
                context = develop(source, developed, record["sha256"])
                develop_seconds = perf_counter() - develop_started
                master_icc = process(developed, attempt / "image", context, selected["pipeline"])
                verification_started = perf_counter()
                context.verify(developed)
                check_recipe()
                if job_identity(record, selected) != job:
                    raise ValueError("processing recipe mutated during image processing")
                if file_record(source)["sha256"] != record["sha256"]:
                    raise ValueError("source changed during processing")
                manifest = build_completion(job, attempt, shape=context.shape,
                                            icc=master_icc, look_timing=(develop_seconds, verification_started))
                for name in names:
                    publish(attempt / name, job)
                # Verify local bytes again after all upload callbacks.
                if manifest["artifacts"] != [file_record(attempt / n) for n in names]:
                    raise ValueError("outputs changed during upload")
                context.verify(developed)
                check_recipe()
                if file_record(source)["sha256"] != record["sha256"]:
                    raise ValueError("source changed during upload")
                completion = attempt / MANIFEST_NAME
                completion.write_bytes(canonical_bytes(manifest))
                publish(completion, job)
            if not remote_complete(job):
                raise ValueError("remote completion read-back did not verify")
            check_recipe()
            if file_record(source)["sha256"] != record["sha256"]:
                raise ValueError("source changed during completion read-back")
            completed.append(job["id"])
        except Exception as exc:  # noqa: BLE001 -- isolate image failures; batch raises below.
            lens_failure = getattr(exc, "lens_correction", None)
            if attempt is not None and isinstance(lens_failure, dict):
                (attempt / "image.json").write_bytes(canonical_bytes({
                    "status": "failed", "lens_correction": lens_failure,
                    "quality_approved": False}))
            failed.append({"source": source.relative_to(input_dir).as_posix(),
                           "error": f"{type(exc).__name__}: {exc}"})
            emit(f"[failed] {source.name}: {type(exc).__name__}: {exc}")
    report = {"completed": completed, "failed": failed, "quality_approved": False}
    if failed:
        raise RuntimeError(f"batch has {len(failed)} failed image(s); see per-image errors")
    return report
