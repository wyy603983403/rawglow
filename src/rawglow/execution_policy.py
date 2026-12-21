"""Opt-in quality-first planning; no hardware probing or production side effects.

CPU and CUDA use the same native-resolution FP32 quality contract. Hardware
names are deliberately not used to infer installed runtime/model support.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionPlan:
    backend: str
    provider: str
    work_long: int
    workers: int
    intra_op_threads: int
    inter_op_threads: int = 1
    precision: str = "fp32"
    float_chain: bool = True
    tiff_bits: int = 16


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def plan_execution(
    *,
    width: int,
    height: int,
    cpu_budget: int,
    backend: str = "cpu",
    available_providers: tuple[str, ...] = ("CPUExecutionProvider",),
    workers: int = 1,
) -> ExecutionPlan:
    """Describe an explicit native-resolution plan without executing it.

    cpu_budget must be the caller's allocated CPU count, not host cpu_count.
    The caller must also enforce memory/disk/time limits and verify actual
    session providers. Provider availability alone is not an inference test.
    No automatic model, tile, precision or resolution downgrade is allowed.
    """
    for name, value in (("width", width), ("height", height),
                        ("cpu_budget", cpu_budget), ("workers", workers)):
        _positive_integer(name, value)
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    if workers > cpu_budget:
        raise ValueError("workers exceed allocated CPU budget")
    provider = "CPUExecutionProvider" if backend == "cpu" else "CUDAExecutionProvider"
    if provider not in available_providers:
        raise ValueError(f"requested provider unavailable: {provider}")
    return ExecutionPlan(
        backend=backend, provider=provider, work_long=max(width, height),
        workers=workers, intra_op_threads=max(1, cpu_budget // workers),
    )
