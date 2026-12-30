"""Peak memory measurement with ``tracemalloc``.

NumPy reports its data buffers to ``tracemalloc``, so the peak covers every array created
during a call. Internal work buffers of the BLAS library and memory retained by the
allocator are not covered; the result is therefore not the resident set size.

:func:`process_peak_memory` reads the peak resident memory of the whole process from the operating
system instead. It contains the interpreter and all libraries, never decreases, and counts pages
only after they have been touched. The two quantities must not be mixed.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import tracemalloc
from collections.abc import Callable
from typing import NamedTuple, TypeVar

T = TypeVar("T")


class MemoryUse(NamedTuple):
    """Bytes allocated by a call at its peak and those still alive after it returned."""

    peak: int
    retained: int


def measure_memory(function: Callable[[], T]) -> tuple[T, MemoryUse]:
    """Return the result of a call and the memory allocated on top of existing data.

    The result of the call is part of both numbers. Tracing slows Python code down, so
    memory and latency must be measured in separate calls.
    """
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc is already active")
    gc.collect()
    tracemalloc.start()
    try:
        result = function()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, MemoryUse(peak, retained)


def measure_peak_memory(function: Callable[[], T]) -> tuple[T, int]:
    """Return ``(result, peak)``; see :func:`measure_memory`."""
    result, use = measure_memory(function)
    return result, use.peak


def process_peak_memory() -> int:
    """Return the peak resident set size of this process in bytes."""
    if sys.platform == "win32":
        return _windows_memory_counters().PeakWorkingSetSize
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def _windows_memory_counters() -> ctypes.Structure:
    from ctypes import wintypes

    sizes = (
        "PeakWorkingSetSize",
        "WorkingSetSize",
        "QuotaPeakPagedPoolUsage",
        "QuotaPagedPoolUsage",
        "QuotaPeakNonPagedPoolUsage",
        "QuotaNonPagedPoolUsage",
        "PagefileUsage",
        "PeakPagefileUsage",
    )

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            *((name, ctypes.c_size_t) for name in sizes),
        ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    if not kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters
