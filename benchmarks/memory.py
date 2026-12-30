"""Peak memory measurement with ``tracemalloc``.

NumPy reports its data buffers to ``tracemalloc``, so the peak covers every array created
during a call. Internal work buffers of the BLAS library and memory retained by the
allocator are not covered; the result is therefore not the resident set size.
"""

from __future__ import annotations

import gc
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
