"""Internal dtype and finiteness policy shared by every module of the package.

Dtype policy
------------
* Supported dtypes are float16, float32 and float64. Nothing else is accepted,
  and operands of one call must share a dtype: no implicit promotion happens.
* float16 inputs are widened to float32 for all accumulation (matrix products,
  exponentials, sums). The result is rounded back to float16 exactly once.
* float32 and float64 inputs are processed in their own precision.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]
# An attention function that a layer calls; the backward package substitutes a recording one.
Kernel = Callable[..., tuple[FloatArray, FloatArray]]

SUPPORTED_DTYPES = (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64))


def validate_dtype(dtype: DTypeLike, name: str) -> np.dtype:
    """Return ``dtype`` as ``np.dtype``; raise ``TypeError`` if it is unsupported."""
    resolved = np.dtype(dtype)
    if resolved not in SUPPORTED_DTYPES:
        raise TypeError(
            f"{name} must have dtype float16, float32 or float64, got {resolved}"
        )
    return resolved


def as_float_array(x: ArrayLike, name: str) -> FloatArray:
    """Convert ``x`` to an array and reject unsupported dtypes."""
    array = np.asarray(x)
    validate_dtype(array.dtype, name)
    return array


def require_same_dtype(**arrays: FloatArray) -> np.dtype:
    """Return the common dtype of ``arrays``; raise ``TypeError`` if they differ."""
    dtypes = {name: array.dtype for name, array in arrays.items()}
    if len(set(dtypes.values())) != 1:
        listing = ", ".join(f"{name}={dtype}" for name, dtype in dtypes.items())
        raise TypeError(f"operands must share one dtype, got {listing}")
    return next(iter(dtypes.values()))


def accumulation_dtype(dtype: np.dtype) -> np.dtype:
    """Return the dtype used for intermediate arithmetic on ``dtype`` inputs."""
    return np.dtype(np.float32) if dtype == np.float16 else dtype


def require_finite(array: FloatArray, name: str) -> None:
    """Raise ``ValueError`` if ``array`` contains NaN or infinity."""
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")


def round_result(array: FloatArray, dtype: np.dtype, name: str) -> FloatArray:
    """Round an accumulated result to ``dtype``.

    Raises ``FloatingPointError`` if a value is not representable, so that finite
    inputs never silently produce a non-finite result.
    """
    with np.errstate(over="ignore", under="ignore"):
        result = array.astype(dtype, copy=False)
    if not np.isfinite(result).all():
        raise FloatingPointError(f"{name} overflowed the range of {dtype}")
    return result
