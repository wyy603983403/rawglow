"""Independent AI candidate lane: admission, device-agnostic recipe, execution proof.

This module never downloads weights, never enables a model by default and never
claims photographic quality. It decides whether a *registered* model may run as
an explicit research candidate, builds the recipe shared by CPU and CUDA, and
turns ONNX Runtime evidence into an honest execution record.

Rules enforced here:

* weights must have a recorded SHA256 in ``docs/model-sources.json`` and the
  local file must hash to it; unknown hashes never pass;
* an upstream code licence must be recorded (weight terms remain flagged);
* FP32 is the only admitted precision; actual ONNX bytes must pass a conservative
  graph-type audit. This is not proof of runtime kernel precision or quality;
* model input ICC must certify an explicitly supported sRGB encoding; a profile
  description alone never establishes transfer curves or colour primaries;
* tiling is an explicit recipe field; out-of-memory is a failure, never a cue to
  reduce resolution, bit depth, precision or tile size;
* "available providers" or a session's provider list is not proof of CUDA
  execution. Proof comes from per-node placement in an ORT profile.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .colab_jobs import canonical_bytes
from .onnx_precision import PrecisionAuditRejected, audit_onnx_fp32

PRECISIONS = ("fp32", "fp16", "bf16", "tf32")
# Task-matched candidates already in the registry. Their training domain is
# sRGB-encoded camera images (SIDD real noise); feeding them linear or wide-gamut
# data is a domain mismatch, so the input encoding is part of the recipe.
LANE_SPECS = {
    "denoise_nafnet_w32": {"task": "real_noise_denoise", "training_domain": "SIDD sRGB",
                           "input_encoding": "srgb_encoded_float32_0_1"},
    "denoise_nafnet_w64": {"task": "real_noise_denoise", "training_domain": "SIDD sRGB",
                           "input_encoding": "srgb_encoded_float32_0_1"},
    "denoise_restormer_real": {"task": "real_noise_denoise", "training_domain": "SIDD sRGB",
                               "input_encoding": "srgb_encoded_float32_0_1"},
    "denoise_scunet_real_psnr": {"task": "real_noise_denoise",
                                 "training_domain": "synthetic real-noise model on sRGB",
                                 "input_encoding": "srgb_encoded_float32_0_1"},
}
# Compute-heavy operators that must be on the requested provider for a device claim.
HEAVY_OPS = frozenset({"Conv", "ConvTranspose", "MatMul", "Gemm", "FusedConv",
                       "FusedMatMul", "Attention", "MultiHeadAttention", "Einsum"})
EXPECTED_PROVIDER = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}


class CandidateRejected(ValueError):
    """The model may not run as a lane candidate; the baseline is kept."""


def _canonical(value) -> bytes:
    return canonical_bytes(value)


def _require_fp32(precision: str) -> None:
    if type(precision) is not str or precision not in PRECISIONS:
        raise CandidateRejected(f"unknown precision {precision!r}")
    if precision != "fp32":
        raise CandidateRejected(
            "non-FP32 candidates are disabled until completed FP32 reference records "
            "and in-graph precision verification are integrated")


def admit_srgb_input(profile: bytes) -> dict:
    """Certify actual supported sRGB ICC encoding, without converting any pixels.

    A caller must supply the ICC attached to the actual model input, and retain
    this certificate with its recipe/evidence. This check does not infer colour
    from a filename or description, validate pixels, or certify model quality.
    """
    from rawglow.core.float_color import native_srgb_certificate

    try:
        certificate = native_srgb_certificate(profile)
    except ValueError as error:
        raise CandidateRejected("valid sRGB-encoded RGB ICC required") from error
    if certificate is None:
        raise CandidateRejected("input ICC is not a supported sRGB-encoded RGB profile")
    return certificate


REGISTRY_FILES = ("model_pool.yaml", "hires_models.yaml", "models.lock.yaml")


def load_registry_models(root: Path) -> list[dict]:
    """All registry entries plus the source inventory, read-only."""
    import yaml

    models = []
    for name in REGISTRY_FILES:
        models.extend(yaml.safe_load((Path(root) / name).read_text(encoding="utf-8"))["models"])
    return models


def load_sources(root: Path) -> dict:
    return json.loads((Path(root) / "docs" / "model-sources.json").read_text(encoding="utf-8"))


def admit_candidate(name: str, *, registry_models: list[dict], sources: dict,
                    models_root: Path, precision: str = "fp32",
                    fp32_reference_job: str | None = None) -> dict:
    """Audit a snapshot of the actual weight bytes; do not execute the model.

    This is evidence at admission time, not a runtime file handle. The opt-in
    model_executor rechecks the exact bytes it passes to ORT against this
    digest and certificate; reopening an unchecked path would invalidate it.
    """
    if name not in LANE_SPECS:
        raise CandidateRejected(f"{name} is not a registered lane candidate")
    _require_fp32(precision)
    matches = [model for model in registry_models if model.get("name") == name]
    if len(matches) != 1:
        raise CandidateRejected(f"{name} must appear exactly once in the registries")
    model = matches[0]
    if "fp16" in name or "fp16" in str(model.get("path", "")):
        raise CandidateRejected("FP16-exported weights are not an FP32 candidate")
    if model.get("input_range") not in (None, [0, 1]) or model.get("color", "rgb") != "rgb":
        raise CandidateRejected("candidate must take RGB in [0, 1]")
    source = [entry for entry in sources["models"] if entry["path"] == model["path"]]
    if len(source) != 1:
        raise CandidateRejected("no single source record for the weight file")
    source = source[0]
    expected = source.get("sha256")
    if not expected:
        raise CandidateRejected(f"{model['path']} has no recorded SHA256 ({source['status']})")
    licence = source.get("code_license")
    if not licence or not licence.get("spdx"):
        raise CandidateRejected("upstream licence not recorded")
    weight = Path(models_root) / Path(model["path"]).name
    if weight.is_symlink() or not weight.is_file():
        raise CandidateRejected(f"weight file missing: {weight.name}")
    try:
        payload = weight.read_bytes()
    except OSError:
        raise CandidateRejected("weight file could not be read") from None
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise CandidateRejected("weight SHA256 differs from the recorded value")
    try:
        graph_precision = audit_onnx_fp32(payload, expected_sha256=expected)
    except PrecisionAuditRejected as error:
        raise CandidateRejected(f"weight graph precision rejected: {error}") from None
    if (graph_precision["input_types"] != ["FLOAT"]
            or graph_precision["output_types"] != ["FLOAT"]):
        raise CandidateRejected("candidate requires one actual FLOAT input and output")
    return {"name": name, **LANE_SPECS[name], "weight": {
        "path": model["path"], "sha256": actual, "bytes": len(payload),
        "status": source["status"], "upstream_url": source.get("upstream_url"),
        "checkpoint_urls": source.get("checkpoint_download_urls", []),
        "code_license": licence["spdx"], "weight_terms_verified": False},
        "precision": precision, "graph_precision": graph_precision,
        "fp32_reference_job": fp32_reference_job}


def lane_recipe(candidate: dict, *, tile: int | None, overlap: int, strength: float) -> dict:
    """Device-agnostic recipe; CPU and CUDA runs of it share ``recipe_sha256``."""
    if tile is not None and (type(tile) is not int or tile < 64):
        raise ValueError("tile must be None (whole image) or an int >= 64")
    if type(overlap) is not int or overlap < 0 or (tile is not None and overlap * 2 >= tile):
        raise ValueError("overlap must be a non-negative int smaller than half the tile")
    if type(strength) is not float or not math.isfinite(strength) or not 0.0 < strength <= 1.0:
        raise ValueError("strength must be a float in (0, 1]")
    if type(candidate) is not dict:
        raise ValueError("candidate must be a JSON object")
    payload = _canonical({"schema_version": 1, "candidate": candidate, "tile": tile,
                          "overlap": overlap, "strength": strength, "resolution": "native",
                          "output_bits": 16, "on_out_of_memory": "fail",
                          "quality_approved": False})
    return {"recipe": json.loads(payload), "recipe_sha256": hashlib.sha256(payload).hexdigest()}


def session_options(backend: str, precision: str, *, device_id: int = 0) -> tuple[list, dict]:
    """Request FP32 execution options; this neither converts nor inspects a graph."""
    if type(backend) is not str or backend not in EXPECTED_PROVIDER:
        raise ValueError("backend must be cpu or cuda")
    _require_fp32(precision)
    if type(device_id) is not int or device_id < 0:
        raise ValueError("device_id must be a non-negative integer")
    if backend == "cpu":
        return ["CPUExecutionProvider"], {}
    options = {"device_id": str(device_id), "use_tf32": "0"}
    # No CPU fallback in the requested list: placement is verified from the profile.
    return [("CUDAExecutionProvider", options)], options


def node_placement(profile_events: list[dict]) -> dict:
    """Count executed nodes per provider from an ORT ``enable_profiling`` trace."""
    placement, heavy = {}, {}
    for event in profile_events:
        args = event.get("args") or {}
        if event.get("cat") != "Node" or "provider" not in args:
            continue
        provider, op = args["provider"], args.get("op_name", "?")
        placement[provider] = placement.get(provider, 0) + 1
        if op in HEAVY_OPS:
            heavy.setdefault(provider, {}).setdefault(op, 0)
            heavy[provider][op] += 1
    return {"nodes_by_provider": placement, "heavy_ops_by_provider": heavy}


def execution_record(backend: str, *, session_providers: list[str], requested_options: dict,
                     actual_options: dict, profile_events: list[dict], runtime: dict) -> dict:
    """Honest execution evidence; ``device_verified`` only from node placement."""
    expected = EXPECTED_PROVIDER[backend]
    placement = node_placement(profile_events)
    heavy = placement["heavy_ops_by_provider"]
    elsewhere = {provider: ops for provider, ops in heavy.items() if provider != expected}
    verified = bool(heavy.get(expected)) and not elsewhere
    if backend == "cuda":
        tf32 = str((actual_options.get("CUDAExecutionProvider") or {}).get("use_tf32"))
        if tf32 != requested_options.get("use_tf32"):
            verified = False
    return {"backend": backend, "expected_provider": expected,
            "session_providers": list(session_providers),
            "requested_provider_options": requested_options,
            "actual_provider_options": actual_options, "placement": placement,
            "heavy_ops_off_device": elsewhere, "device_verified": verified,
            "runtime": runtime, "quality_approved": False}


def require_device(record: dict) -> None:
    if not record["device_verified"]:
        raise RuntimeError(f"{record['backend']} execution not proven by node placement: "
                           f"{record['heavy_ops_off_device'] or 'no heavy ops recorded'}")


def compare_to_reference(reference, candidate) -> dict:
    """Numerical difference between native uint16 or normalized float RGB outputs.

    Numbers inform, they never approve: visual review on native-size crops is
    still required, and a shape or dtype mismatch is an error, not a resize.
    """
    import numpy as np

    reference, candidate = np.asarray(reference), np.asarray(candidate)
    for output in (reference, candidate):
        if output.ndim != 3 or output.shape[2] != 3 or not output.size:
            raise ValueError("nonempty HxWx3 RGB outputs required")
        if output.dtype not in (np.dtype("uint16"), np.dtype("float32"), np.dtype("float64")):
            raise ValueError("supported output dtype is uint16, float32 or float64")
        if not np.isfinite(output).all():
            raise ValueError("outputs must contain only finite values")
        if output.dtype.kind == "f" and (np.any(output < 0) or np.any(output > 1)):
            raise ValueError("float RGB outputs must be normalized to [0, 1]")
    if reference.shape != candidate.shape:
        raise ValueError("outputs must have identical native shape; no resampling")
    if reference.dtype != candidate.dtype:
        raise ValueError("outputs must have identical dtype")
    scale = 65535.0 if reference.dtype == np.uint16 else 1.0
    diff = np.abs(reference.astype(np.float64) - candidate.astype(np.float64)) / scale
    mse = float(np.mean(diff * diff))
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "p99_abs": float(np.quantile(diff, 0.99)),
            "psnr_db": None if mse == 0 else float(10 * math.log10(1.0 / mse)),
            "identical": bool(mse == 0), "visual_review_required": True}


def lane_identity(recipe: dict, execution: dict) -> str:
    """Job identity = shared recipe + actual execution evidence (device differs)."""
    if type(recipe) is not dict or "recipe" not in recipe or "recipe_sha256" not in recipe:
        raise ValueError("recipe content and SHA256 are required")
    if type(recipe["recipe"]) is not dict:
        raise ValueError("recipe content must be a JSON object")
    actual_sha = hashlib.sha256(_canonical(recipe["recipe"])).hexdigest()
    if recipe["recipe_sha256"] != actual_sha:
        raise ValueError("recipe content does not match its SHA256")
    keys = ("backend", "expected_provider", "requested_provider_options", "runtime")
    return hashlib.sha256(_canonical({"recipe": actual_sha,
                                      "execution": {key: execution[key] for key in keys}})
                          ).hexdigest()
