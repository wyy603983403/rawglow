"""Explicit Linux NVIDIA identity checks for CUDA model inference."""

from __future__ import annotations

import csv
import ctypes as ct
import platform
import subprocess
import uuid


def _check(status, operation):
    if status != 0:
        raise RuntimeError(f"GPU identity query failed: {operation} ({status})")


def _pci(value):
    domain, bus, tail = value.strip().lower().split(":")
    return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{tail}"


def cuda_device(device_id):
    """Resolve a CUDA-visible ordinal through the driver, then match nvidia-smi by UUID."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("the CUDA look lane requires Linux x86_64")
    if type(device_id) is not int or device_id < 0:
        raise ValueError("CUDA device must be a nonnegative visible ordinal")
    driver = ct.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ct.c_uint]
    driver.cuDeviceGet.argtypes = [ct.POINTER(ct.c_int), ct.c_int]
    driver.cuDeviceGetUuid_v2.argtypes = [ct.c_void_p, ct.c_int]
    driver.cuDeviceGetPCIBusId.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    _check(driver.cuInit(0), "cuInit")
    device = ct.c_int()
    _check(driver.cuDeviceGet(ct.byref(device), device_id), "cuDeviceGet")
    raw_uuid, bus = (ct.c_ubyte * 16)(), ct.create_string_buffer(64)
    _check(driver.cuDeviceGetUuid_v2(ct.byref(raw_uuid), device), "cuDeviceGetUuid_v2")
    _check(driver.cuDeviceGetPCIBusId(bus, len(bus), device), "cuDeviceGetPCIBusId")
    identifier = "GPU-" + str(uuid.UUID(bytes=bytes(raw_uuid)))
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=uuid,pci.bus_id,name,driver_version", "--format=csv,noheader"],
        check=True, text=True, capture_output=True, timeout=30)
    matches = [row for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
               if len(row) == 4 and row[0].strip().lower() == identifier.lower()]
    if len(matches) != 1 or _pci(matches[0][1]) != _pci(bus.value.decode("ascii")):
        raise RuntimeError("CUDA UUID/PCI identity does not match nvidia-smi")
    return {"device_id": device_id, "uuid": identifier, "pci_bus_id": _pci(matches[0][1]),
            "name": matches[0][2].strip(), "driver_version": matches[0][3].strip()}
