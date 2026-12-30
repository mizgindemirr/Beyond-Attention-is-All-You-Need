"""Internal validation and averaging shared by the analysis functions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from attention._numerics import BoolArray, as_float_array
from attention.masking import as_mask

Float64Array = NDArray[np.float64]


def as_distributions(
    weights: ArrayLike, min_ndim: int = 2
) -> tuple[Float64Array, BoolArray]:
    """Validate attention weights and return ``(p, valid)``.

    ``p`` is a float64 copy whose non-zero rows are renormalised, which removes the
    rounding of low-precision weights. ``valid`` has the shape of ``p`` without its last
    axis and is false for all-zero rows, i.e. for queries whose keys were all masked.
    """
    array = as_float_array(weights, "weights")
    if array.ndim < min_ndim:
        layout = "(..., h, T, S)" if min_ndim == 3 else "(..., T, S)"
        raise ValueError(f"weights must have shape {layout}, got {array.shape}")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("weights must be finite and non-negative")
    p = array.astype(np.float64)
    total = p.sum(axis=-1, keepdims=True)
    info = np.finfo(array.dtype)
    # Rounding of S entries: relative part, plus half a subnormal per underflowed entry.
    tolerance = 16 * float(info.eps) + array.shape[-1] * float(info.smallest_subnormal)
    valid = total[..., 0] > 0
    if (np.abs(total[..., 0][valid] - 1.0) > tolerance).any():
        raise ValueError("every row of weights must sum to one or be entirely zero")
    p /= np.where(total > 0, total, 1.0)
    return p, valid


def apply_query_mask(valid: BoolArray, query_mask: ArrayLike | None) -> BoolArray:
    """Restrict ``valid`` ``(..., h, T)`` to queries selected by ``(..., T)``."""
    if query_mask is None:
        return valid
    mask = as_mask(query_mask, "query_mask")
    if mask.ndim < 1:
        raise ValueError("query_mask must have shape (..., T)")
    try:
        return valid & np.broadcast_to(mask[..., np.newaxis, :], valid.shape)
    except ValueError as error:
        raise ValueError(
            f"query_mask of shape {mask.shape} does not match weights with "
            f"(..., h, T) = {valid.shape}"
        ) from error


def mean_over_queries(values: Float64Array, valid: BoolArray) -> Float64Array:
    """Average over the last axis where ``valid``; NaN if nothing is valid."""
    count = valid.sum(axis=-1)
    total = np.where(valid, values, 0.0).sum(axis=-1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def entropy(p: Float64Array) -> Float64Array:
    """Return the Shannon entropy in nats over the last axis, with 0 log 0 = 0."""
    return -np.sum(p * np.log(np.where(p > 0, p, 1.0)), axis=-1) + 0.0
