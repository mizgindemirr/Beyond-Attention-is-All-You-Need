"""Peak memory measurement with ``tracemalloc``.

NumPy reports its data buffers to ``tracemalloc``, so the peak covers every array created
during a call. Internal work buffers of the BLAS library and memory retained by the
allocator are not covered; the result is therefore not the resident set size.
"""

from __future__ import annotations

import gc
import tracemalloc
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def measure_peak_memory(function: Callable[[], T]) -> tuple[T, int]:
    """Return ``(result, peak)`` with the peak bytes allocated on top of existing data.

    The result of the call is part of the peak. Tracing slows Python code down, so
    memory and latency must be measured in separate calls.
    """
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc is already active")
    gc.collect()
    tracemalloc.start()
    try:
        result = function()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, peak
