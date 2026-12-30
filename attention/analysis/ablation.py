r"""Selection and removal of heads, and the effect of a removal on the predictions.

Removing head ``i`` replaces its output ``H_i`` by zero before the output projection,

.. math:: Y' = [H_1; \ldots; 0; \ldots; H_h] \, W_O + b, \qquad Y - Y' = H_i W_O^{(i)} .

All other quantities of the layer are unchanged. Nothing is retrained, and zero is not a typical
output of a head: the measured effect belongs to this intervention.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from attention._numerics import FloatArray, as_float_array

Float64Array = NDArray[np.float64]


def remove_head_outputs(heads: ArrayLike, removed: ArrayLike) -> FloatArray:
    """Return a copy of head outputs ``(..., h, T, d_v)`` with the ``removed`` heads set to zero."""
    result = as_float_array(heads, "heads").copy()
    if result.ndim < 3:
        raise ValueError(f"heads must have shape (..., h, T, d_v), got {result.shape}")
    result[..., head_indices(removed, result.shape[-3]), :, :] = 0
    return result


def select_heads(scores: ArrayLike, count: int, *, highest: bool) -> NDArray[np.intp]:
    """Return the ``count`` heads with the highest or lowest ``(h,)`` scores, sorted by index.

    Ties are resolved in favour of the lower index.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or np.isnan(values).any():
        raise ValueError("scores must be a vector (h,) without NaN")
    number = operator.index(count)
    if not 0 <= number <= values.size:
        raise ValueError(f"cannot select {number} of {values.size} heads")
    order = np.argsort(-values if highest else values, kind="stable")
    return np.sort(order[:number])


def log_softmax(logits: ArrayLike) -> Float64Array:
    """Return the log-probabilities of logits ``(..., V)`` in float64."""
    z = as_float_array(logits, "logits").astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or infinite values")
    z -= z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def prediction_divergence(logits: ArrayLike, reference: ArrayLike) -> Float64Array:
    """Return ``KL(reference || logits)`` in nats of the predicted distributions, ``(...)``."""
    p, q = log_softmax(reference), log_softmax(logits)
    if p.shape != q.shape:
        raise ValueError(f"shapes differ: {q.shape} and {p.shape}")
    return np.maximum(np.sum(np.exp(p) * (p - q), axis=-1), 0.0)


def token_losses(logits: ArrayLike, tokens: ArrayLike) -> Float64Array:
    """Return the cross-entropy in nats of every next token, shape ``(..., T - 1)``.

    ``logits`` ``(..., T, V)`` at position ``t`` predict the token ``t + 1`` of ``(..., T)``.
    """
    ids = np.asarray(tokens)
    log_p = log_softmax(logits)
    if ids.shape != log_p.shape[:-1]:
        raise ValueError(f"tokens {ids.shape} do not match logits {log_p.shape}")
    return -np.take_along_axis(log_p[..., :-1, :], ids[..., 1:, np.newaxis], axis=-1)[..., 0]


def head_indices(heads: ArrayLike, num_heads: int) -> NDArray[np.intp]:
    indices = np.asarray(heads)
    if indices.size == 0:
        return np.empty(0, dtype=np.intp)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("heads must be given as a sequence of integers")
    if indices.min() < 0 or indices.max() >= num_heads:
        raise ValueError(f"head indices must lie in [0, {num_heads - 1}]")
    return indices.astype(np.intp)
