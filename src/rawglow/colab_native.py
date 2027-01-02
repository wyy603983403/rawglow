"""Notebook adapter for an isolated native CPU baseline, not a GPU quality claim."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from time import perf_counter

from .colab_jobs import (
    MANIFEST_NAME,
    canonical_bytes,
    file_record,
    matching_transfer,
    remote_completion_matches,
    run_batch,
)
from .darktable import ExportOptions, export_image
from .dependency_lock import (
    lock_name,
    normalize,
    order_by_import_path,
    verify_dependency_record,
)
from .frontend_install import DARKTABLE_VERSION, verify_install
from .frontend_install import identity as install_record_identity
from .native_lens import POLICY as LENS_POLICY
from .native_lens import export_lens_corrected

FOLDER_MIME = "application/vnd.google-apps.folder"


def verify_checkout(repo_dir: Path, commit: str) -> None:
    if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("a full fixed Git commit is required")
    def git(*args):
        return subprocess.run(["git", "-C", str(repo_dir), *args], check=True,
                              text=True, capture_output=True).stdout.strip()

    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain"):
        raise ValueError("code checkout differs from fixed commit or contains changes")


def environment_record() -> dict:
    """Record actual versions, not a claim that compatibility ranges are locked."""
    search = [str(Path(entry or ".").resolve()) for entry in sys.path]
    copies = {}
    for dist in metadata.distributions():
        copies.setdefault(normalize(str(dist.metadata["Name"])), []).append(dist)
    packages, shadowed = [], []
    for name in sorted(copies):
        found = copies[name]
        if len(found) > 1:
            # Same rule as the dependency lock: a lower-priority copy is recorded,
            # never silently merged; unplaceable or co-located copies are refused.
            found = order_by_import_path(found, search)
            if found is None:
                raise ValueError(f"ambiguous installed distribution {name}")
            shadowed += [[str(dist.metadata["Name"]), dist.version] for dist in found[1:]]
        packages.append([str(found[0].metadata["Name"]), found[0].version])
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "shadowed_packages": shadowed,
            "thread_environment": {key: os.environ.get(key) for key in (
                "PIC_CPU_BUDGET", "PIC_WORKERS", "PIC_PARALLEL_TILES", "PIC_ORT_PROVIDER",
                "PIC_USE_FP16", "PIC_FLOAT_CHAIN", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


class DriveJobs:
    """Recipe-separated folders. Verified completion is written by run_batch last."""

    def __init__(self, *, drive, parent, children, upload):
        self.drive, self.parent = drive, parent
        self.children, self.upload = children, upload

    def folder(self, job, *, create=False):
        name = "job-" + job["id"]
        matches = [item for item in self.children(self.parent) if item["name"] == name]
        if len(matches) > 1 or (matches and matches[0]["mimeType"] != FOLDER_MIME):
            raise ValueError("ambiguous Drive job directory")
        if matches:
            return matches[0]["id"]
        if not create:
            return None
        return self.drive.files().create(
            body={"name": name, "parents": [self.parent], "mimeType": FOLDER_MIME},
            fields="id").execute()["id"]

    def publish(self, path, job):
        self.upload(path, self.folder(job, create=True))

    def complete(self, job):
        folder = self.folder(job)
        if folder is None:
            return False
        files = self.children(folder)
        matches = [item for item in files if item["name"] == MANIFEST_NAME]
        if len(matches) != 1 or matches[0]["mimeType"] == FOLDER_MIME:
            return False
        item = matches[0]
        try:
            size = int(item.get("size", "0"))
        except (TypeError, ValueError):
            return False
        if not 0 < size <= 4 * 1024 * 1024:
            return False
        content = self.drive.files().get_media(fileId=item["id"]).execute()
        if not isinstance(content, bytes):
            raise TypeError("Drive manifest download must return bytes")
        transfer = {"name": MANIFEST_NAME, "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "md5": hashlib.md5(content).hexdigest()}
        if not matching_transfer(transfer, item):
            return False
        try:
            manifest = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        return remote_completion_matches(manifest, job, files)


def run_native_baseline(*, repo_dir, repo_commit, input_dir, output_dir, drive=None,
                        refined_folder=None, children=None, upload=None, raw_engine="darktable",
                        native_resolution=True, cpu_budget=2, darktable_install=None,
                        dependency_lock=None, jobs=None, look=None, batch_runner=None,
                        backend="cpu", device=0, upscale=None):
    """Run the model-free CPU baseline or the explicit CPU/CUDA finishing look.

    ``look`` (optional) switches to the finishing-look lane: a dict with
    ``params`` (complete :data:`look.LOOK_V1`-style parameters), ``face_model`` and
    ``matte_model`` paths (pinned YuNet / MODNet), and optionally ``metadata_tool``
    (default :class:`look_lane.ExifTool`). The look parameters, both model records
    and the exiftool version enter the recipe, so look and baseline jobs never
    share an identity or a remote location. ``quality_approved`` stays false.

    ``darktable_install`` is the record from :func:`frontend_install.install_darktable`;
    without it a preinstalled ``darktable-cli`` is used and marked unverified.
    ``dependency_lock`` is the record from :func:`dependency_lock.prepare_dependencies`.
    Both enter the job identity, so locked/pinned and unpinned runs never share results.
    ``jobs`` is an alternative remote store with ``publish(path, job)`` and
    ``complete(job)`` (for example a cloud-drive job store); otherwise the Drive
    arguments build a :class:`DriveJobs`.
    ``batch_runner`` optionally replaces :func:`colab_jobs.run_batch`, receiving
    the same keyword arguments, including the frozen recipe and its verification
    callback. This lets a durable scheduler reuse the existing rendering pipeline;
    omitting it retains the original batch behavior.
    Native development enables metadata-first lens correction in its own job
    identity. Unsupported calibration fails explicitly; it is never skipped.
    ``backend="cpu"`` retains CPU-only model and finishing execution.
    ``backend="cuda"`` requires ``look`` and a pinned install, verifies the selected
    CUDA-visible ``device`` through GPU UUID binding and actual inference, and
    records the CUDA GPU identity separately. Darktable always uses CPU development;
    missing model evidence never falls back.
    ``upscale`` explicitly adds an x2 TIFF to the CUDA look's local jobs; the
    default leaves the existing recipe, processing and completion contract intact.
    """
    if jobs is None and None in (drive, refined_folder, children, upload):
        raise ValueError("either a jobs store or all Drive callbacks are required")
    if jobs is not None and any(v is not None for v in (drive, refined_folder, children, upload)):
        raise ValueError("pass either a jobs store or Drive callbacks, not both")
    if raw_engine != "darktable" or native_resolution is not True:
        raise ValueError("native baseline requires darktable and no resolution downgrade")
    if type(cpu_budget) is not int or cpu_budget < 1:
        raise ValueError("explicit positive CPU budget required")
    if backend not in ("cpu", "cuda") or type(device) is not int or device < 0:
        raise ValueError("backend must be cpu/cuda and device a nonnegative CUDA ordinal")
    if backend == "cpu" and device != 0:
        raise ValueError("--device applies only to the CUDA backend")
    if backend == "cuda" and look is None:
        raise ValueError("CUDA backend is available only for the explicit look lane")
    upscale_options = None
    if upscale is not None:
        if backend != "cuda" or look is None:
            raise ValueError("upscale requires the explicit CUDA look lane")
        from .local_jobs import LocalJobs
        if (not isinstance(jobs, LocalJobs) or getattr(jobs, "supports_upscale", False) is not True
                or batch_runner is not None):
            raise ValueError("upscale requires LocalJobs and the default batch runner")
        if (not isinstance(upscale, dict) or not {"scale", "model"} <= set(upscale)
                or set(upscale) - {"scale", "strength", "model"}
                or not isinstance(upscale["model"], (str, os.PathLike))):
            raise ValueError("upscale needs scale, model and optional strength")
        from . import upscale as upscale_module
        upscale_options = upscale_module.validate_options(upscale["scale"], upscale.get("strength"),
                                                          backend=backend)
        if upscale_options is None:
            raise ValueError("an explicit upscale specification requires scale 2")
    repo_dir = Path(repo_dir)
    verify_checkout(repo_dir, repo_commit)
    os.environ.update({"PIC_ORT_PROVIDER": "cpu", "PIC_USE_FP16": "0",
                       "PIC_WORKERS": "1", "PIC_PARALLEL_TILES": "0",
                       "PIC_FLOAT_CHAIN": "1", "PIC_CPU_BUDGET": str(cpu_budget),
                       "OMP_NUM_THREADS": str(cpu_budget), "OPENBLAS_NUM_THREADS": str(cpu_budget),
                       "MKL_NUM_THREADS": str(cpu_budget), "NUMEXPR_NUM_THREADS": str(cpu_budget)})
    if backend == "cuda":
        os.environ["PIC_ORT_PROVIDER"] = "cuda"
    lane = "native" if look is None else "look"
    if dependency_lock is None:
        dependency_lock = {"status": "not_recorded", "byte_reproducible": False}
    elif dependency_lock.get("status") not in ("hash_locked", "unlocked_explicit"):
        raise ValueError("unknown dependency lock status")
    if dependency_lock.get("status") == "hash_locked":
        verify_dependency_record(dependency_lock, repo_dir / "requirements" / lock_name(lane=lane))
    if darktable_install is not None:
        verify_install(darktable_install, full=True)
        binary = Path(darktable_install["wrapper"]["path"])
        install_identity = {"source": "pinned_official_appimage",
                            **install_record_identity(darktable_install)}
    else:
        binary = shutil.which("darktable-cli")
        if not binary:
            raise RuntimeError(f"darktable-cli {DARKTABLE_VERSION} is required")
        binary = Path(binary).resolve(strict=True)
        install_identity = {"source": "preinstalled_unverified"}
    version = subprocess.run([str(binary), "--version"], check=True, capture_output=True,
                             text=True).stdout.strip()
    if not re.search(rf"darktable[^\n]*\b{re.escape(DARKTABLE_VERSION)}\b", version):
        raise ValueError(f"native baseline is bound to Darktable {DARKTABLE_VERSION}")

    from rawglow.core.developed_source import bind_developed_source
    from rawglow.lens_correction import read_exif
    options = ExportOptions(binary=str(binary), bit_depth=16, disable_opencl=True, isolated=True)
    look_spec = _prepare_look(look, backend=backend, device=device)
    if look_spec and look.get("retouch", "off") != "off":
        from .portrait_models import AGE_REV, SEGFACE_REV
        from .portrait_retouch import STRENGTH, Retoucher

        style = look["retouch"]
        if style not in STRENGTH:
            raise ValueError("retouch must be natural, strong or off")
        target = f"cuda:{device}" if backend == "cuda" else "cpu"
        look_spec["retoucher"] = Retoucher(Path(look["face_model"]).parent, style, target)
        look_spec["pipeline"]["retouch_profile"] = {
            "style": style, "low_frequency_fraction": STRENGTH[style],
            "policy": "p1e-age-mass-v3", "segface_revision": SEGFACE_REV, "age_revision": AGE_REV,
            "device": target,
        }
    cuda = None
    if backend == "cuda":
        from . import look_cuda
        from .colour_cuda import CudaColour
        cuda = look_cuda.prepare(install=darktable_install, model=look_spec["matte_model"],
                                 device_id=device, threads=cpu_budget)
        look_spec["cuda"] = cuda
        look_spec["colour_operations"] = CudaColour(device)
        look_spec["pipeline"]["cuda_colour"] = look_spec["colour_operations"].record
    upscaler = None
    if upscale_options is not None:
        upscaler = upscale_module.prepare(model=Path(upscale["model"]), device_id=device,
                                         threads=cpu_budget, strength=upscale_options["strength"])
        look_spec["upscaler"] = upscaler
    pipeline = {"master": "unchanged_developed_tiff", "preview": "ICC_to_sRGB_float32_to_png8",
                "do_tone": False, "do_denoise": False, "do_lens": True,
                "lens_correction": LENS_POLICY,
                "face_restorer": "none", "retouch_profile": "none", "do_matte_bg": False,
                "do_grade": False, "work_long": None, "scale": 1,
                "adaptive_exposure": False, "adaptive_model": False}
    if look_spec is not None:
        pipeline.update(look_spec["pipeline"])
    models = [] if look_spec is None else look_spec["models"]
    if upscaler is not None:
        pipeline["upscale"] = upscaler.record
        models = [*models, upscaler.model_record]
    recipe = {"schema_version": 1, "code_commit": repo_commit,
              "mode": "native_cpu_baseline" if look_spec is None else "native_cpu_look",
              "environment": environment_record(),
              "models": models,
              "darktable": {"version": version, "binary": file_record(binary),
                            "options": asdict(options), "timeout": None,
                            "install": install_identity},
              "dependency_lock": dependency_lock,
              "pipeline": pipeline, "gpu_inference_verified": False,
              "scene_adaptive_quality_approved": False}
    if cuda is not None:
        recipe.update(mode="native_cuda_look", execution_backend=cuda.record,
                      gpu_inference_verified=True)

    def verify_recipe(frozen):
        verify_checkout(repo_dir, frozen["code_commit"])
        if (environment_record() != frozen["environment"]
                or file_record(binary) != frozen["darktable"]["binary"]):
            raise ValueError("execution environment changed during batch")
        if darktable_install is not None:
            verify_install(darktable_install)
        if frozen["dependency_lock"].get("status") == "hash_locked":
            verify_dependency_record(frozen["dependency_lock"],
                                     repo_dir / "requirements" / lock_name(lane=lane))
        if look_spec is not None:
            actual_models = look_spec["verify"]()
            if upscaler is not None:
                upscaler.recheck()
                if upscaler.record != frozen["pipeline"]["upscale"]:
                    raise ValueError("upscale execution record changed during batch")
                actual_models = [*actual_models, upscaler.model_record]
            if actual_models != frozen["models"]:
                raise ValueError("look model files changed during batch")
        if cuda is not None:
            cuda.recheck()
            if cuda.record != frozen["execution_backend"]:
                raise ValueError("CUDA execution record changed during batch")

    from functools import cache

    from . import native_profiled_denoise as profiled

    @cache
    def denoise_catalog():
        return profiled.read_catalog(profiled.catalog_path(binary, darktable_install))

    denoise_plans = {}

    def recipe_for_source(source, base):
        metadata = read_exif(str(source))
        iso = profiled.high_iso(metadata)
        if iso is None:
            return base
        plan, blob = profiled.plan(metadata, iso, *denoise_catalog())
        denoise_plans[source] = blob
        return {**base, "pipeline": {**base["pipeline"], "profiled_denoise": plan}}

    lens_audits, bright_audits = {}, {}

    def develop(source, destination, original_sha):
        # Keep the plan: a retried development must apply the same denoise.
        denoise = denoise_plans.get(source)
        extra = {"profiled_denoise": denoise} if denoise is not None else {}

        def export(target, **reduced):
            return export_lens_corrected(source, target, options=options, timeout=None,
                                         exporter=export_image, **extra, **reduced)

        if look_spec is not None and "bright_faces" in look_spec["pipeline"]:
            audit, bright_audits[str(Path(destination).resolve())] = _develop_for_faces(
                export, source, destination, look_spec)
        else:
            audit = export(destination)
        lens_audits[str(Path(destination).resolve())] = audit
        return bind_developed_source(source, destination, metadata_reader=read_exif,
                                     expected_original_sha256=original_sha)

    def process(source, destination, context, params):
        lens = lens_audits.pop(str(Path(source).resolve()))
        bright = bright_audits.pop(str(Path(source).resolve()), None)
        if look_spec is not None:
            floor = (bright or {}).get("minimum_reference_median")
            profile = _process_look(source, destination, context, params,
                                    look_spec if floor is None else {**look_spec, "minimum_reference": floor})
            sidecar = destination.with_suffix(".json")
            record = json.loads(sidecar.read_bytes())
            if "profiled_denoise" in params:
                record["profiled_denoise"] = {**params["profiled_denoise"], **lens.pop("profiled_denoise")}
            record["lens_correction"] = lens
            if bright is not None:
                record["bright_faces"] = bright
            sidecar.write_bytes(canonical_bytes(record))
            return profile
        import numpy as np
        from PIL import Image

        # Keep the actual developed master byte-for-byte, not relabelled sRGB.
        master = destination.with_suffix(".tif")
        shutil.copyfile(source, master)
        if file_record(master)["sha256"] != context.developed_sha256:
            raise ValueError("native master copy differs from actual developed TIFF")
        rgb, audit = context.decode(source)
        preview = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        del rgb
        Image.fromarray(preview).save(destination.with_suffix(".png"),
                                      icc_profile=context.working_icc)
        destination.with_suffix(".json").write_bytes(canonical_bytes({
            "source_context": context.audit(), "pipeline": params,
            "master_unchanged": True, "preview_color_conversion": audit,
            "lens_correction": lens,
            "preview_bits": 8, "gpu_inference_run": False, "quality_approved": False}))
        return context.input_icc

    if jobs is None:
        jobs = DriveJobs(drive=drive, parent=refined_folder, children=children, upload=upload)
    runner = run_batch if batch_runner is None else batch_runner
    return runner(input_dir=input_dir, output_dir=output_dir, recipe=recipe,
                  develop=develop, process=process, remote_complete=jobs.complete,
                  publish=jobs.publish, verify_recipe=verify_recipe,
                  **({"recipe_for_source": recipe_for_source} if look_spec is not None else {}))


def _prepare_look(look, *, backend="cpu", device=0):
    if look is None:
        return None
    from . import faces, look_lane, matte
    from .look import (
        EDGE_POLICY,
        FILL_POLICY,
        GAMUT_POLICY,
        LIFT_POLICY,
        LOOK_PRESETS,
        validate_look,
    )
    from .shadow_denoise import POLICY, validate_shadow_denoise

    if not isinstance(look, dict) or not {"params", "face_model", "matte_model"} <= set(look):
        raise ValueError("look needs params, face_model and matte_model")
    params = validate_look(look["params"])
    protect_people = look.get("protect_people", False)
    if type(protect_people) is not bool:
        raise ValueError("protect_people must be a boolean")
    noise = validate_shadow_denoise(look.get("shadow_denoise"))
    face_model, matte_model = Path(look["face_model"]), Path(look["matte_model"])
    tool = look.get("metadata_tool") or look_lane.ExifTool()
    scene, people_policy = None, "rich-person-colour-n2b-v1"
    if "scene_model" in look:
        if not protect_people or not isinstance(look["scene_model"], (str, os.PathLike)):
            raise ValueError("OneFormer scene model requires people protection and a model directory")
        from . import (
            backlit_subject,
            body_skin_colour,
            bright_faces,
            clothing_colour,
            face_hue,
            oneformer,
        )
        from .sheer_clothing import POLICY as sheer_policy

        scene_root = Path(look["scene_model"])
        scene_device = f"cuda:{device}" if backend == "cuda" else "cpu"
        scene = oneformer.OneFormer(scene_root, scene_device)
        from .background_chroma import POLICY as background_policy
        from .camera_hue import POLICY as hue_policy
        from .look import FACE_CAMERA_POLICY
        from .people_colour import OUTLINE_POLICY as people_policy
        from .people_colour import OVAL_POLICY
        from .sky_limits import POLICY as sky_policy

    def records():
        face_record = faces.model_record(face_model)
        person_record = matte.model_record(matte_model)
        if backend == "cuda":
            person_record = {**person_record,
                             "runtime": person_record["runtime"].replace("onnxruntime_cpu_",
                                                                       "onnxruntime_cuda_", 1)}
        models = [face_record, person_record]
        if scene is not None:
            models.append(oneformer.model_record(scene_root, scene_device))
        return models

    return {"params": params, "shadow_denoise": noise, "protect_people": protect_people,
            "face_model": face_model, "matte_model": matte_model,
            "scene": scene,
            "tool": tool, "models": records(), "verify": records,
            "pipeline": {"master": "look_v1_uint16_srgb", "look": params,
                         **({"people_colour": people_policy} if protect_people else {}),
                         **({"gamut": GAMUT_POLICY} if protect_people else {}),
                         **({"exposure_lift": LIFT_POLICY} if protect_people else {}),
                         **({"face_fill": FILL_POLICY} if protect_people else {}),
                         **({"lift_edges": EDGE_POLICY} if protect_people else {}),
                         **({"sky_limits": sky_policy} if scene is not None else {}),
                         **({"background_chroma": background_policy} if scene is not None else {}),
                         **({"camera_hue": hue_policy} if scene is not None else {}),
                         **({"camera_edge": clothing_colour.EDGE_POLICY} if scene is not None else {}),
                         **({"camera_alignment": clothing_colour.ALIGN_POLICY} if scene is not None else {}),
                         **({"camera_geometry": clothing_colour.STRAIGHTEN_POLICY} if scene is not None else {}),
                         **({"face_skip": FACE_CAMERA_POLICY} if scene is not None else {}),
                         **({"scene_colour": {"policy": "oneformer-n3b-v2", "device": scene_device}}
                            if scene is not None else {}),
                         **({"clothing_colour": clothing_colour.POLICY} if scene is not None else {}),
                         **({"vivid_clothing": clothing_colour.VIVID_POLICY} if scene is not None else {}),
                         **({"sheer_clothing": sheer_policy} if scene is not None else {}),
                         **({"body_skin_colour": body_skin_colour.POLICY} if scene is not None else {}),
                         **({"face_oval": OVAL_POLICY} if scene is not None else {}),
                         **({"face_hue": face_hue.POLICY} if scene is not None else {}),
                         **({"backlit_subject": backlit_subject.POLICY}
                            if scene is not None and params == LOOK_PRESETS["rich"] else {}),
                         **({"bright_faces": bright_faces.POLICY}
                            if scene is not None and params == LOOK_PRESETS["rich"] else {}),
                         "matte_support_policy": "bounded-resized-matte-v1",
                         **({"shadow_denoise": {"policy": POLICY, "params": noise}}
                            if noise is not None else {}),
                         "look_reference": "camera_embedded_jpeg_median",
                         "metadata_copy": {"tool": "exiftool", "version": tool.version()},
                         "do_tone": True, "adaptive_exposure": True}}


def _bright_face_plan(source, developed, spec):
    """Compare the faces of the developed TIFF with the camera JPEG in ``source``."""
    import tifffile

    from . import bright_faces, faces
    from .clothing_colour import AlignmentError, embedded_camera_jpeg

    try:
        camera = embedded_camera_jpeg(spec["tool"].binary, source)
    except AlignmentError as exc:
        return {"policy": bright_faces.POLICY, "status": "no_reference", "reason": str(exc),
                "reduce_ev": 0.0, "quality_approved": False}
    return bright_faces.plan(tifffile.imread(developed), camera,
                             lambda picture: faces.detect_faces(picture, spec["face_model"]))


def _develop_for_faces(export, source, destination, spec):
    """Develop once; if a face is washed out, replace that by a darker development."""
    import tifffile

    from . import bright_faces

    audit = export(destination)
    bright = _bright_face_plan(source, destination, spec)
    if bright["reduce_ev"]:
        darker = Path(destination).with_name("darker.tif")
        audit = export(darker, reduce_ev=bright["reduce_ev"])
        bright["exposure"] = audit.pop("exposure")
        # The look lifts its input to at least this median; bright areas are protected there.
        median = bright_faces.median_luminance(tifffile.imread(darker))
        bright["minimum_reference_median"] = min(.99, median * 2 ** bright["shadow_lift_ev"])
        os.replace(darker, destination)
    return audit, bright


def _process_look(source, destination, context, params, spec):
    """Developed TIFF -> look master (16-bit sRGB, EXIF carried) + PNG preview + JSON."""
    import numpy as np
    from PIL import Image

    from . import faces, look_lane, matte
    from .colab_jobs import canonical_bytes
    from .look import apply_look

    stages = dict.fromkeys(("modnet", "oneformer", "retouch", "clothing", "sky"), 0.0)
    started = perf_counter()
    rgb, conversion = context.decode(source)  # encoded sRGB float32, verified
    pixels16 = np.rint(rgb * 65535).astype(np.uint16)
    del rgb
    reference = look_lane.camera_reference_median(context.original)
    if "minimum_reference" in spec:  # developed darker for a bright face: keep its shadows
        reference = max(reference or 0., spec["minimum_reference"])
    stages["decode"] = perf_counter() - started
    started = perf_counter()
    found = faces.detect_faces(pixels16, spec["face_model"])
    stages["faces"] = perf_counter() - started
    person = None
    matte_evidence = None

    def matte_for_image(rgb8):
        if "cuda" in spec:
            return spec["cuda"].person_matte(rgb8)
        return matte.person_matte(rgb8, spec["matte_model"]), None

    if found or spec.get("protect_people"):
        started = perf_counter()
        height, width = pixels16.shape[:2]
        scale = 1600 / max(height, width)
        small = np.asarray(Image.fromarray((pixels16 >> 8).astype(np.uint8)).resize(
            (max(32, round(width * scale)), max(32, round(height * scale))), Image.BILINEAR))
        person, matte_evidence = matte_for_image(small)
        stages["modnet"] = perf_counter() - started
    options = {"reference_median": reference, "faces": found, "matte": person,
                   "shadow_denoise": spec["shadow_denoise"]}
    colour_operations = spec.get("colour_operations")
    if colour_operations is not None:
        colour_operations.start_image()
        options["colour_operations"] = colour_operations
    scene_options = {}
    scene_audit = None
    if spec.get("scene") is not None:
        from functools import cache

        from .clothing_colour import (
            AlignmentError,
            camera_core_sampler,
            embedded_camera_jpeg,
            straighten_camera,
        )

        # One camera JPEG read serves the face-skip check and every scene step. It is
        # straightened against whichever picture exists by then; both share their geometry.
        geometry = {"master": pixels16, "record": {"status": "not_read"}}

        @cache
        def read_camera():
            try:
                jpeg = embedded_camera_jpeg(spec["tool"].binary, context.original)
                jpeg, geometry["record"] = straighten_camera(jpeg, geometry["master"])
                return jpeg, None
            except AlignmentError as exc:
                geometry["record"] = {"status": "no_reference", "reason": str(exc)}
                return None, str(exc)

        def camera_jpeg():
            jpeg, error = read_camera()
            if error is not None:
                raise AlignmentError(error)
            return jpeg

        options["face_camera"] = camera_core_sampler(camera_jpeg, pixels16)
        started = perf_counter()
        labels, scene_audit = spec["scene"](pixels16)
        stages["oneformer"] = perf_counter() - started
        scene_options["scene_labels"] = labels
    started = perf_counter()
    if spec.get("protect_people"):
        from .look import LOOK_PRESETS

        shared = spec["params"] == LOOK_PRESETS["rich"]
        out, audit = apply_look(pixels16, spec["params"], protect_people=True,
                                face_reference=shared, **options, **scene_options)
        if found and not shared:
            from .people_colour import finish_face_colour

            reference, _ = apply_look(pixels16, LOOK_PRESETS["vivid"], keep_midtones=True, **options)
            finish_face_colour(out, reference, found)
            del reference
    else:
        out, audit = apply_look(pixels16, spec["params"], **options)
    stages["look"] = perf_counter() - started
    options.pop("face_camera", None)
    if colour_operations is not None:
        audit["cuda_colour"] = colour_operations.audit()
    if scene_audit is not None:
        audit["scene_inference"] = scene_audit
    if "retoucher" in spec:
        if found:
            started = perf_counter()
            out, audit["portrait_retouch"] = spec["retoucher"](out, found)
            stages["retouch"] = perf_counter() - started
        else:
            params = {**params, "retouch_profile": "none"}
    del pixels16, person
    if scene_audit is not None:
        geometry["master"] = out
        from .body_skin_colour import finish_body_skin
        from .clothing_colour import finish_clothing
        from .sky_limits import finish_sky

        started = perf_counter()
        audit["clothing_colour"] = finish_clothing(out, labels, found, camera_jpeg)
        audit["body_skin_colour"] = finish_body_skin(out, labels, found, camera_jpeg, audit["clothing_colour"])
        from .face_hue import finish_face_hue

        audit["face_hue"] = finish_face_hue(
            out, labels, found, options["matte"], camera_jpeg, audit["clothing_colour"])
        from .sheer_clothing import finish_sheer_clothing

        audit["sheer_clothing"] = finish_sheer_clothing(
            out, labels, found, options["matte"], camera_jpeg, audit["clothing_colour"])
        stages["clothing"] = perf_counter() - started

        started = perf_counter()
        audit["sky_limits"] = finish_sky(
            out, labels, found, options["matte"], camera_jpeg, clothing=audit["clothing_colour"])
        stages["sky"] = perf_counter() - started
        from .background_chroma import finish_background_chroma

        started = perf_counter()
        audit["background_chroma"] = finish_background_chroma(
            out, labels, found, options["matte"], camera_jpeg,
            sky=audit["sky_limits"], clothing=audit["clothing_colour"])
        audit["background_chroma"]["seconds"] = perf_counter() - started
        from .camera_hue import finish_camera_hue

        started = perf_counter()
        audit["camera_hue"] = finish_camera_hue(
            out, labels, found, options["matte"], camera_jpeg, sky=audit["sky_limits"], clothing=audit["clothing_colour"])
        audit["camera_hue"]["seconds"] = perf_counter() - started
        audit["camera_geometry"] = geometry["record"]
        geometry.clear()
        read_camera.cache_clear()
    if "backlit_subject" in params:
        from .backlit_subject import finish_backlit_subject

        started = perf_counter()
        audit["backlit_subject"] = finish_backlit_subject(out, found, matte_for_image, labels)
        audit["backlit_subject"]["seconds"] = perf_counter() - started
    master = destination.with_suffix(".tif")
    started = perf_counter()
    look_lane.write_master(master, out, context.working_icc)
    stages["write_tiff"] = perf_counter() - started
    started = perf_counter()
    carried = look_lane.carry_metadata(spec["tool"], context.developed, master)
    stages["metadata"] = perf_counter() - started
    upscale_audit = None
    if "upscaler" in spec:
        upscale_audit = spec["upscaler"].process(out, master.with_name("image-x2.tif"), context.working_icc,
                                               source_master=master, metadata_tool=spec["tool"])
        if not isinstance(upscale_audit, dict):
            raise ValueError("upscale processor must return an audit object")
    started = perf_counter()
    preview = np.rint(out / 257).astype(np.uint8)
    del out
    Image.fromarray(preview).save(destination.with_suffix(".png"), icc_profile=context.working_icc,
                                  compress_level=1)
    del preview
    stages["write_png"] = perf_counter() - started
    audit["stage_seconds"] = stages
    destination.with_suffix(".json").write_bytes(canonical_bytes({
        "source_context": context.audit(), "pipeline": params, "look_audit": audit,
        "faces": found, "matte_used": audit["matte_used"], "metadata": carried,
        "decode": conversion, "master_unchanged": False, "preview_bits": 8,
        "gpu_inference_run": False, "quality_approved": False,
        **({"gpu_inference_run": matte_evidence is not None,
            "execution": {**spec["cuda"].record, "modnet": matte_evidence,
                          "modnet_preflight": spec["cuda"].preflight}}
           if "cuda" in spec else {}),
        **({"upscale": upscale_audit, "gpu_inference_run": True} if "upscaler" in spec else {})}))
    return context.working_icc
