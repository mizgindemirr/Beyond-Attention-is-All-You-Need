"""Array operations shared by all backward passes."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import (
    FloatArray,
    accumulation_dtype,
    as_float_array,
    require_finite,
    round_result,
)


def as_upstream_gradient(
    gradient: ArrayLike,
    shape: tuple[int, ...],
    dtype: np.dtype,
    name: str = "grad_output",
) -> FloatArray:
    """Validate an upstream gradient and return it in the accumulation dtype.

    A gradient must have exactly the shape and dtype of the forward result it belongs to.
    Broadcasting it would silently change the loss that is differentiated.
    """
    array = as_float_array(gradient, name)
    if array.dtype != dtype:
        raise TypeError(f"{name} must have the forward dtype {dtype}, got {array.dtype}")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    require_finite(array, name)
    return array.astype(accumulation_dtype(dtype), copy=False)


def round_gradient(gradient: FloatArray, dtype: np.dtype, name: str) -> FloatArray:
    """Round a gradient to ``dtype``; raise ``FloatingPointError`` if it overflows."""
    return round_result(gradient, dtype, f"gradient of {name}")


def contract(a: FloatArray, b: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    r"""Return :math:`\sum A^\top B` with the given shape.

    ``a`` has shape ``(..., N, m)`` and ``b`` ``(..., N, n)``; ``shape`` ends in
    ``(m, n)``. Batch axes that are absent from ``shape``, or have length one there, are
    summed. This is the adjoint of broadcasting an operand of that shape in the forward
    pass. It covers shared key/value heads, unbatched operands and projection weights.

    The sum is not formed from separate products per batch element: summed axes are merged
    with the axis ``N``, so a single product accumulates all contributions and no array
    of the broadcast size is created.
    """
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    target = (1,) * (len(batch) - len(shape) + 2) + shape[:-2]
    summed = [i for i, (n, t) in enumerate(zip(batch, target)) if n != t]
    if summed:
        kept = [i for i in range(len(batch)) if i not in summed]
        a, b = (_merge_axes(x, batch, kept, summed) for x in (a, b))
    return np.matmul(np.swapaxes(a, -1, -2), b).reshape(shape)


def _merge_axes(
    x: FloatArray, batch: tuple[int, ...], kept: list[int], summed: list[int]
) -> FloatArray:
    """Move the ``summed`` batch axes next to the axis ``N`` and merge them with it."""
    n, features = x.shape[-2:]
    full = np.broadcast_to(x, (*batch, n, features))
    ordered = full.transpose(*kept, *summed, len(batch), len(batch) + 1)
    merged = math.prod(batch[i] for i in summed) * n
    return ordered.reshape(*(batch[i] for i in kept), merged, features)
