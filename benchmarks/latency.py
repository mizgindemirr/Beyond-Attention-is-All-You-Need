"""Latency measurement and description of the execution environment."""

from __future__ import annotations

import ctypes
import gc
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np


@dataclass(frozen=True)
class LatencyStats:
    """Summary of repeated wall-clock measurements in seconds."""

    mean: float
    median: float
    std: float
    p95: float
    minimum: float
    repeats: int

    @classmethod
    def from_samples(cls, samples: list[float]) -> LatencyStats:
        """Summarise ``samples``; needs at least two for the sample deviation."""
        if len(samples) < 2:
            raise ValueError("at least two samples are required")
        x = np.asarray(samples, dtype=np.float64)
        return cls(
            mean=float(x.mean()),
            median=float(np.median(x)),
            std=float(x.std(ddof=1)),
            p95=float(np.percentile(x, 95)),
            minimum=float(x.min()),
            repeats=len(samples),
        )


def measure_latency(
    functions: Mapping[str, Callable[[], object]], *, warmup: int = 2, repeats: int = 20
) -> dict[str, LatencyStats]:
    """Time every function ``repeats`` times after ``warmup`` untimed calls.

    The functions are called in turn within every repetition, so that slow drifts of the
    clock frequency or background load affect all of them alike. Results are discarded
    after the clock is read, and the garbage collector is disabled meanwhile.
    """
    samples: dict[str, list[float]] = {name: [] for name in functions}
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for repetition in range(warmup + repeats):
            for name, function in functions.items():
                start = time.perf_counter()
                result = function()
                elapsed = time.perf_counter() - start
                del result
                if repetition >= warmup:
                    samples[name].append(elapsed)
    finally:
        if enabled:
            gc.enable()
    return {name: LatencyStats.from_samples(values) for name, values in samples.items()}


def environment() -> dict[str, str]:
    """Describe hardware, software and thread configuration."""
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {
        "cpu": _cpu_model(),
        "logical_cpus": str(os.cpu_count()),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "blas": f"{blas.get('name')} {blas.get('version')}",
        "blas_threads_requested": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "blas_threads_active": _openblas_threads(),
    }


def _cpu_model() -> str:
    """Return the marketing name of the processor, or a generic description."""
    try:
        if sys.platform == "win32":
            import winreg

            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _openblas_threads() -> str:
    """Ask the OpenBLAS library bundled with NumPy for its thread count."""
    libraries = Path(np.__file__).parent.parent / "numpy.libs"
    for path in libraries.glob("*openblas*"):
        try:
            library = ctypes.CDLL(str(path))
            return str(library.scipy_openblas_get_num_threads64_())
        except (OSError, AttributeError):
            continue
    return "unknown"
