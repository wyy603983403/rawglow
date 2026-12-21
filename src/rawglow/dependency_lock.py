"""Hash-locked dependency gate for the Colab native baseline.

A lock file is a pip requirements file in which every line is ``name==version``
with at least one ``--hash=sha256:...``, plus two required header directives::

    # target-python: 3.12
    # target-platform: x86_64-manylinux_2_28

One lock exists per target interpreter, named ``colab-native-cp<MAJOR><MINOR>.lock``
(see :func:`lock_name`); the runtime selects the lock for its own Python and a
lock whose header disagrees with its file name is refused. Generate it with
``make colab-lock COLAB_LOCK_PYTHON=3.x`` on a machine that can reach PyPI. This
module never invents hashes; without a lock the notebook stops unless the
operator explicitly opts into an unlocked install, which is recorded in the job
identity so unlocked outputs can never be reused as locked ones.
"""

from __future__ import annotations

import hashlib
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

_LOCK_FILE = re.compile(r"colab-(?:native|look)-cp(3)(\d+)\.lock")
LANES = ("native", "look")
# Packages the native baseline actually imports (numpy, Pillow, tifffile, OpenCV
# via lens_correction, PyYAML via core.registry, EXIF readers, rawpy lazily).
# onnxruntime is optional for this lane and intentionally absent.
UNLOCKED_FALLBACK = ("numpy<3", "Pillow>=10", "tifffile>=2023.0",
                     "opencv-python-headless>=4.8,<5", "PyYAML", "exifread",
                     "lensfunpy==1.18.0", "rawpy>=0.18")
_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!_-]+)$")
_HASH = re.compile(r"^--hash=sha256:([0-9a-f]{64})$")
_LOADED_MODULES = {
    "numpy": "numpy",
    "pillow": "PIL",
    "tifffile": "tifffile",
    "opencv-python-headless": "cv2",
    "pyyaml": "yaml",
    "exifread": "exifread",
    "lensfunpy": "lensfunpy",
    "rawpy": "rawpy",
    "onnxruntime": "onnxruntime",
}


class DependencyLockError(RuntimeError):
    """Raised when a lock is missing, malformed or does not match the runtime."""


def lock_name(python: tuple | None = None, lane: str = "native") -> str:
    """File name of the lock for ``python`` (default: the running interpreter).

    ``native`` is the model-free baseline lock; ``look`` adds onnxruntime for the
    finishing look's person matte and keeps every shared pin identical.
    """
    if lane not in LANES:
        raise DependencyLockError(f"unknown dependency lane {lane!r}")
    major, minor = tuple(python or sys.version_info[:2])[:2]
    return f"colab-{lane}-cp{major}{minor}.lock"


def check_lock_name(lock: dict, lock_path: Path) -> None:
    """A lock's file name must state the same interpreter as its header."""
    match = _LOCK_FILE.fullmatch(Path(lock_path).name)
    if not match or f"{match.group(1)}.{match.group(2)}" != lock["target"]["python"]:
        raise DependencyLockError(f"{Path(lock_path).name} does not match its target-python "
                                  f"{lock['target']['python']}")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lock(text: str) -> dict:
    """Strictly parse a single-target lock; reject anything not hash-pinned."""
    target, packages, logical = {}, {}, []
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        header = re.fullmatch(r"#\s*target-(python|platform):\s*(\S+)", line)
        if header:
            if header.group(1) in target:
                raise DependencyLockError(f"duplicate target-{header.group(1)} directive")
            target[header.group(1)] = header.group(2)
            continue
        if not line or line.startswith("#"):
            if pending:
                raise DependencyLockError("dangling line continuation")
            continue
        pending += " " + line.rstrip("\\").strip()
        if not line.endswith("\\"):
            logical.append(pending.strip())
            pending = ""
    if pending:
        raise DependencyLockError("dangling line continuation")
    if set(target) != {"python", "platform"}:
        raise DependencyLockError("lock needs target-python and target-platform directives")
    if not re.fullmatch(r"3\.\d+", target["python"]):
        raise DependencyLockError("target-python must be MAJOR.MINOR")
    for entry in logical:
        requirement, *options = entry.split()
        match = _REQUIREMENT.match(requirement)
        if not match:
            raise DependencyLockError(f"not an exact name==version pin: {requirement}")
        hashes = []
        for option in options:
            found = _HASH.match(option)
            if not found:
                raise DependencyLockError(f"unsupported lock option: {option}")
            hashes.append(found.group(1))
        if not hashes:
            raise DependencyLockError(f"missing sha256 hash for {requirement}")
        name = normalize(match.group(1))
        if name in packages:
            raise DependencyLockError(f"duplicate package {name}")
        packages[name] = {"version": match.group(2), "hashes": sorted(set(hashes))}
    if not packages:
        raise DependencyLockError("lock contains no packages")
    return {"target": target, "packages": packages}


def check_target(lock: dict, *, python: tuple | None = None, machine: str | None = None) -> None:
    """The lock describes one interpreter/architecture; refuse any other."""
    python = python or sys.version_info[:2]
    actual = f"{python[0]}.{python[1]}"
    if actual != lock["target"]["python"]:
        raise DependencyLockError(f"lock targets Python {lock['target']['python']}, "
                                  f"runtime is {actual}")
    machine = (machine or platform.machine()).lower()
    if not lock["target"]["platform"].startswith(machine + "-"):
        raise DependencyLockError(f"lock targets {lock['target']['platform']}, runtime is {machine}")


def install_command(lock_path: Path) -> list[str]:
    # pip trusts an already-installed matching version without checking its wheel
    # hash. Reinstall even those versions so every selected artifact meets the lock.
    return [sys.executable, "-m", "pip", "install", "--require-hashes", "--no-deps",
            "--only-binary=:all:", "--force-reinstall", "-r", str(lock_path)]


def search_rank(dist, search: list[str]) -> int | None:
    """Index of the import-path entry holding ``dist``; None when it cannot be placed."""
    locate = getattr(dist, "locate_file", None)
    if locate is None:
        return None
    try:
        base = str(Path(locate("")).resolve())
    except (OSError, TypeError, ValueError):
        return None
    return search.index(base) if base in search else None


def order_by_import_path(copies: list, search: list[str]) -> list | None:
    """Copies of one project, imported copy first; None if that copy is not unique.

    The first copy must sit on a known import-path entry that no other copy
    shares. Lower-priority copies can never be imported, so several of them may
    share an entry (Ubuntu ships some packages with both egg-info and dist-info).
    Any copy that cannot be placed on the path makes the order unknown.
    """
    ranks = [search_rank(dist, search) for dist in copies]
    if None in ranks or ranks.count(min(ranks)) != 1:
        return None
    return [dist for _, dist in sorted(zip(ranks, copies), key=lambda item: item[0])]


def verify_installed(lock: dict, distributions=None, search_path=None) -> dict:
    """Every locked package must resolve, first on the import path, to its pin.

    A runtime may carry other copies of a package in lower-priority directories
    (Colab ships Ubuntu's apt ``python3-numpy`` under ``/usr/lib/python3/dist-packages``,
    after pip's ``/usr/local/lib/python3.X/dist-packages``). Such a copy can never
    be imported, so it is allowed only when both copies sit on distinct, known
    import-path entries with the pinned one first (see :func:`order_by_import_path`).
    A copy that cannot be placed, shares the pinned copy's entry, or precedes the
    pin is refused. Returns the shadowed versions
    so they enter the job identity.
    """
    search = [str(Path(entry or ".").resolve()) for entry in
              (sys.path if search_path is None else search_path)]
    found = {}
    for dist in (distributions if distributions is not None else metadata.distributions()):
        found.setdefault(normalize(str(dist.metadata["Name"])), []).append(dist)
    shadowed = {}
    for name, pinned in lock["packages"].items():
        copies = found.get(name, [])
        versions = sorted(dist.version for dist in copies)
        if len(copies) > 1:
            ordered = order_by_import_path(copies, search)
            if ordered is None:
                raise DependencyLockError(f"{name} installed as {versions} in locations that "
                                          "do not establish which one is imported; lock pins "
                                          f"{pinned['version']}")
            copies = ordered[:1]
            shadowed[name] = sorted(dist.version for dist in ordered[1:])
        if [dist.version for dist in copies] != [pinned["version"]]:
            effective = [dist.version for dist in copies]
            raise DependencyLockError(f"{name} installed as {effective or versions}, "
                                      f"lock pins {pinned['version']}")
    return shadowed


def verify_loaded_versions(lock: dict) -> None:
    """Refuse stale imports left in a notebook kernel after pip changes packages.

    Only inspect modules already loaded; importing or reloading binary extensions
    here would not safely replace objects used by other modules in the kernel.
    """
    for name, module_name in _LOADED_MODULES.items():
        if name not in lock["packages"] or module_name not in sys.modules:
            continue
        module = sys.modules[module_name]
        loaded = vars(module).get("__version__") if hasattr(module, "__dict__") else None
        expected = lock["packages"][name]["version"]
        # OpenCV reports its three-part upstream version, not the wheel's fourth
        # packaging revision. verify_installed separately checks that full pin.
        if name == "opencv-python-headless" and re.fullmatch(r"\d+\.\d+\.\d+\.\d+", expected):
            expected = expected.rsplit(".", 1)[0]
        if not isinstance(loaded, str) or loaded != expected:
            reported = repr(loaded) if isinstance(loaded, str) else "unknown"
            raise DependencyLockError(
                f"{module_name} is already loaded with version {reported}; lock expects "
                f"{expected}. Restart the Colab runtime, then rerun dependency setup; "
                "do not reload modules in place.")


def verify_dependency_record(record: dict, lock_path: Path, *, distributions=None,
                             python=None, machine=None) -> None:
    """Recheck the actual lock and runtime instead of trusting a saved status label."""
    lock_path = Path(lock_path)
    if not isinstance(record, dict) or record.get("status") != "hash_locked":
        raise DependencyLockError("dependency record must be hash_locked")
    if record.get("lock_name") != lock_path.name:
        raise DependencyLockError("dependency record lock_name does not match the lock file")
    try:
        content = lock_path.read_bytes()
    except OSError as error:
        raise DependencyLockError(f"cannot read dependency lock {lock_path.name}") from error
    digest = hashlib.sha256(content).hexdigest()
    if record.get("lock_sha256") != digest:
        raise DependencyLockError("dependency lock SHA-256 does not match its record")
    try:
        lock = parse_lock(content.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise DependencyLockError("dependency lock is not UTF-8") from error
    check_lock_name(lock, lock_path)
    packages = {name: item["version"] for name, item in lock["packages"].items()}
    if record.get("target") != lock["target"] or record.get("packages") != packages:
        raise DependencyLockError("dependency record target/packages do not match the lock file")
    check_target(lock, python=python, machine=machine)
    if verify_installed(lock, distributions) != record.get("shadowed", {}):
        raise DependencyLockError("shadowed lower-priority distributions changed since setup")
    verify_loaded_versions(lock)
    if lock_path.read_bytes() != content:
        raise DependencyLockError("dependency lock changed during verification")


def prepare_dependencies(lock_path: Path, *, allow_unlocked: bool = False,
                         runner=subprocess.run, python=None, machine=None,
                         distributions=None) -> dict:
    """Install from the hash lock, or (only if explicitly allowed) from ranges.

    Returns the record that becomes part of the job identity.
    """
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        if allow_unlocked is not True:
            raise DependencyLockError(
                f"{lock_path.name} is missing; generate it with `make colab-lock "
                f"COLAB_LOCK_PYTHON={sys.version_info[0]}.{sys.version_info[1]}` on a machine "
                "with PyPI access, or explicitly set ALLOW_UNLOCKED_DEPENDENCIES=True")
        runner([sys.executable, "-m", "pip", "install", "-q", *UNLOCKED_FALLBACK], check=True)
        return {"status": "unlocked_explicit", "requirements": list(UNLOCKED_FALLBACK),
                "byte_reproducible": False}
    content = lock_path.read_bytes()
    lock = parse_lock(content.decode("utf-8"))
    check_lock_name(lock, lock_path)
    check_target(lock, python=python, machine=machine)
    runner(install_command(lock_path), check=True)
    if hashlib.sha256(lock_path.read_bytes()).hexdigest() != hashlib.sha256(content).hexdigest():
        raise DependencyLockError("lock file changed during install")
    shadowed = verify_installed(lock, distributions)
    verify_loaded_versions(lock)
    return {"status": "hash_locked", "lock_name": lock_path.name,
            "lock_sha256": hashlib.sha256(content).hexdigest(), "target": lock["target"],
            "packages": {name: item["version"] for name, item in sorted(lock["packages"].items())},
            "shadowed": shadowed, "byte_reproducible": False}
