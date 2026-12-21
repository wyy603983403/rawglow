"""Conservative evidence from one darktable 5.6 CPU export diagnostic log."""

from __future__ import annotations

import re


def inspect_cpu_export_log(log: str) -> dict:
    """Recognize a single complete CPU pipe, not arbitrary version log formats.

    Truncated, multiple-export, GPU or unsupported logs yield unknown rather
    than claiming denoising was absent. This does not audit settings inside
    demosaic or any downstream AI/postprocessing stage.
    """
    starts = list(re.finditer(r"pipe starting\s+CPU\s+\[export\]", log))
    finishes = list(re.finditer(r"pipe finished\s+CPU\s+\[export\]", log))
    result = {"status": "unknown", "processed_modules": [],
              "profiled_denoise_executed": None, "automatic_apply": False}
    if len(starts) != 1 or len(finishes) != 1 or starts[0].end() >= finishes[0].start():
        return result
    segment = log[starts[0].end():finishes[0].start()]
    # A mixed-device stage must not disappear from a CPU-only interpretation.
    devices = re.findall(r"process\s+(\S+)\s+\[export\]", segment)
    completed_devices = re.findall(r"\[export\] processed `[^']+' on (\S+)", segment)
    if any(device != "CPU" for device in [*devices, *completed_devices]):
        return result
    modules = re.findall(r"\[export\] processed `([a-z0-9_]+)' on CPU", segment)
    # Both pipe and perf channels are required; pipe boundaries alone are not
    # proof that an absent module did not execute.
    scheduled = re.findall(r"process\s+CPU\s+\[export\]\s+([a-z0-9_]+)\s+", segment)
    if not modules or scheduled != modules or not {"rawprepare", "colorout"} <= set(modules):
        return result
    if "[export_job] exported to " not in log[finishes[0].end():]:
        return result
    result.update(status="complete_cpu_export", processed_modules=modules,
                  profiled_denoise_executed="denoiseprofile" in modules)
    return result
