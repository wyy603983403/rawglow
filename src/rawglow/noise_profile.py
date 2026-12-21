"""Read-only camera/ISO evidence; never enables or computes denoising."""
from __future__ import annotations

import math


def inspect_noise_profile(database: dict, *, make: str, model: str, iso: float) -> dict:
    """Report exact profile availability, not runtime module activation.

    No fuzzy camera aliases, nearest-ISO substitution or coefficient transfer
    to rendered sRGB. Unknown schema versions and duplicate matches fail closed.
    """
    if (not isinstance(make, str) or not make.strip()
            or not isinstance(model, str) or not model.strip()):
        raise ValueError("camera make and model required")
    if isinstance(iso, bool) or not isinstance(iso, (int, float)) or not math.isfinite(iso) or iso <= 0:
        raise ValueError("ISO must be finite and positive")
    if (not isinstance(database, dict)
            or type(database.get("version")) is not int
            or database["version"] != 0
            or not isinstance(database.get("noiseprofiles"), list)):
        raise ValueError("unsupported noise profile schema")
    matches = []
    for maker in database["noiseprofiles"]:
        if maker["maker"].strip().casefold() != make.strip().casefold():
            continue
        for camera in maker["models"]:
            if camera["model"].strip().casefold() == model.strip().casefold():
                matches.append(camera)
    report = {"status": "camera_not_found", "automatic_apply": False,
              "runtime_activation_verified": False, "available_isos": []}
    if not matches:
        return report
    if len(matches) != 1:
        raise ValueError("ambiguous camera profiles")
    values = []
    for profile in matches[0]["profiles"]:
        value = profile["iso"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid profile ISO")
        for key in ("a", "b"):
            coefficients = profile[key]
            if (not isinstance(coefficients, list) or len(coefficients) != 3
                    or any(isinstance(x, bool) or not isinstance(x, (int, float))
                    or not math.isfinite(x) for x in coefficients)):
                raise ValueError("invalid profile coefficients")
        values.append(value)
    if len(values) != len(set(values)):
        raise ValueError("duplicate ISO profiles")
    report.update(status="exact_profile_available" if iso in values else "iso_not_exact",
                  available_isos=sorted(values))
    return report
