"""Where the image work runs: a PyTorch GPU (CUDA or ROCm) or the CPU.

PyTorch is optional.  ROCm builds expose AMD GPUs through ``torch.cuda`` too, so one code
path serves both vendors.  ``"auto"`` scores every allowed GPU by what it can give now - its
free memory times its idle share (utilisation from the driver: AMD sysfs, ``nvidia-smi``) -
and picks the best, so a shared host's idle GPU wins and a saturated one is avoided.  Without
PyTorch or a usable GPU, descriptors are matched with OpenCV and the run maps without the
depth model and the dense surface.

GPUs are excluded by index or, robustly, by PCI bus (``"pci:3b,pci:0x5e"``): runtimes number
GPUs differently (HIP's order is not rocm-smi's), the bus is the physical card.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Exclusion:
    indices: frozenset[int] = frozenset()
    buses: frozenset[int] = frozenset()

    def __contains__(self, gpu: object) -> bool:
        if not isinstance(gpu, dict):
            return False
        return gpu["index"] in self.indices or gpu.get("bus", -1) in self.buses


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        return None
    return torch


def excluded(text: str) -> Exclusion:
    """``"1,3"`` (indices) and/or ``"pci:3b,pci:0x5e"`` (PCI buses, hex) -> an exclusion."""
    indices, buses = set(), set()
    for item in text.replace(" ", "").split(","):
        if not item:
            continue
        if item.lower().startswith("pci:"):
            buses.add(int(item[4:], 16))
        else:
            indices.add(int(item))
    return Exclusion(frozenset(indices), frozenset(buses))


def _bus_of(text: str) -> int:
    """The bus number from a PCI address: ``0000:43:00.0``, ``00000000:0B:00.0`` or
    ``0B:00.0`` (AMD sysfs, nvidia-smi with and without a domain)."""
    parts = text.strip().split(":")
    if len(parts) >= 3:
        return int(parts[1], 16)
    if len(parts) == 2:
        return int(parts[0], 16)
    raise ValueError(f"not a PCI address: {text!r}")


def load() -> dict[int, float]:
    """Current utilisation (0-100) of every GPU the driver reports, by PCI bus."""
    out: dict[int, float] = {}
    for card in Path("/sys/class/drm").glob("card[0-9]*"):
        busy_file = card / "device" / "gpu_busy_percent"
        if busy_file.exists():
            try:
                card_bus = _bus_of(card.joinpath("device").resolve().name)
                out[card_bus] = float(busy_file.read_text().strip())
            except (OSError, ValueError, IndexError):
                continue
    if shutil.which("nvidia-smi"):  # NVIDIA's driver has no sysfs utilisation
        try:
            text = subprocess.run(
                ["nvidia-smi", "--query-gpu=pci.bus,utilization.gpu", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout
            for line in text.splitlines():
                try:
                    bus_text, busy_text = (part.strip() for part in line.split(",", 1))
                    out.setdefault(_bus_of(bus_text), float(busy_text.split()[0]))
                except (ValueError, IndexError):
                    continue
        except (OSError, subprocess.SubprocessError):
            pass
    return out


def link_errors(bus: int) -> int | None:
    """Corrected PCIe errors so far on the path from a GPU (by PCI bus) to its root port.

    The sum of the AER counters of the GPU and every bridge above it (Linux sysfs).  A path
    whose count keeps rising is a degrading link - the kind that precedes a GPU dropping off
    the bus - so runs log its rate.  None where the counters are not exposed.
    """
    matches = list(Path("/sys/bus/pci/devices").glob(f"*:{bus:02x}:00.0"))
    if not matches:
        return None
    total, found = 0, False
    node = matches[0].resolve()
    while node.name and node != node.parent and node.name != "devices":
        counters = node / "aer_dev_correctable"
        if counters.exists():
            for line in counters.read_text().splitlines():
                if line.startswith("TOTAL_ERR_COR"):
                    total += int(line.split()[1])
                    found = True
        node = node.parent
    return total if found else None


def gpus(exclude: Exclusion | None = None) -> list[dict[str, Any]]:
    """Allowed visible GPUs: index, name, PCI bus, free and total memory (bytes), busy (%).

    Excluded GPUs are not queried (a memory query opens a context on the device).
    """
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return []
    exclude = exclude or Exclusion()
    busy = load()
    out = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        gpu: dict[str, Any] = {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "bus": int(getattr(properties, "pci_bus_id", -1)),
        }
        if gpu in exclude:
            continue
        try:
            free, total = torch.cuda.mem_get_info(index)
        except RuntimeError:
            continue
        gpu.update(free=int(free), total=int(total), busy=busy.get(gpu["bus"], 0.0))
        gpu["score"] = gpu["free"] * (1.0 - 0.9 * gpu["busy"] / 100.0)
        out.append(gpu)
    return out


def limit_threads(threads: int) -> None:
    """Cap the CPU threads OpenCV, BLAS and PyTorch use (0 leaves the library defaults).

    NumPy's bundled OpenBLAS reads its thread count when the library loads, which is before
    a ``sightline`` entry point can set the environment (``python -m sightline.cli`` imports
    the package first); it defaults to every core of the host, and a batch of runs each
    spinning one BLAS thread per core is how a shared host gets constrained.  So the pool is resized
    at runtime as well.
    """
    if threads <= 0:
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, str(threads))
    import cv2

    cv2.setNumThreads(threads)
    torch = _torch()
    if torch is not None:
        torch.set_num_threads(threads)
    _openblas_threads(threads)


def _openblas_threads(threads: int) -> bool:
    """NumPy's OpenBLAS pool resized now (False when its handle cannot be found)."""
    import ctypes
    import glob

    try:
        import numpy as np
    except ImportError:
        return False
    root = os.path.dirname(os.path.dirname(np.__file__))
    for path in glob.glob(os.path.join(root, "numpy.libs", "*openblas*")):
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        for name in (
            "scipy_openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads_64_",
            "openblas_set_num_threads64_",
            "openblas_set_num_threads",
        ):
            try:
                setter = getattr(library, name)
            except AttributeError:
                continue
            setter.argtypes = [ctypes.c_int]
            setter(int(threads))
            return True
    return False


__all__ = [
    "Exclusion",
    "excluded",
    "gpus",
    "limit_threads",
    "link_errors",
    "load",
]
