"""Stateless attention primitives.

Notation: ``T`` query length, ``S`` key length, ``d_k`` key dimension, ``d_v`` value
dimension, ``...`` leading batch dimensions, ``B`` their product.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import (
    BoolArray,
    FloatArray,
    accumulation_dtype,
    as_float_array,
    require_finite,
    require_same_dtype,
    round_result,
)
from attention.masking import as_mask, broadcast_mask


class AttentionResult(NamedTuple):
    """Result of an attention call.

    Attributes
    ----------
    output:
        Array of shape ``(..., T, d_v)``.
    weights:
        Array of shape ``(..., T, S)``. Each row sums to one, or is entirely zero if
        every key was masked for that query.
    """

    output: FloatArray
    weights: FloatArray


def softmax(x: ArrayLike, axis: int = -1, mask: ArrayLike | None = None) -> FloatArray:
    r"""Compute a numerically stable, optionally masked softmax.

    With the support :math:`A = \{i : m_i \wedge x_i > -\infty\}` and
    :math:`c = \max_{i \in A} x_i`,

    .. math:: p_i = \frac{e^{x_i - c}}{\sum_{j \in A} e^{x_j - c}}
              \text{ for } i \in A, \qquad p_i = 0 \text{ otherwise.}

    The shift by ``c`` leaves the result unchanged mathematically. It bounds every
    exponent by zero, so ``exp`` cannot overflow, and makes the denominator at least
    one, so the division is always well defined. If ``A`` is empty the result is zero.

    Parameters
    ----------
    x:
        Logits of any shape with at least one dimension. ``-inf`` is accepted and is
        equivalent to a masked entry.
    axis:
        Axis along which to normalise.
    mask:
        Optional boolean mask broadcastable to ``x.shape``; ``True`` keeps an entry.
        Masked logits are ignored and may hold any value, including NaN.

    Returns
    -------
    Array with the shape and dtype of ``x``. float16 is accumulated in float32.

    Raises
    ------
    ValueError
        If an unmasked logit is NaN or ``+inf``, for which softmax is undefined.

    Notes
    -----
    Time ``O(N)`` and additional memory ``O(N)`` for ``N = x.size``.
    """
    logits = as_float_array(x, "x")
    if logits.ndim == 0:
        raise ValueError("x must have at least one dimension")

    support = np.True_ if mask is None else broadcast_mask(mask, logits.shape)
    if np.any(support & ~(logits < np.inf)):  # NaN < inf is False
        raise ValueError("softmax is undefined for unmasked NaN or +inf logits")

    work = logits.astype(accumulation_dtype(logits.dtype), copy=True)
    softmax_in_place(work, axis, None if mask is None else ~as_mask(mask))
    return round_result(work, logits.dtype, "softmax")


def dot_product_scores(
    query: ArrayLike, key: ArrayLike, *, scale: float | None = None
) -> FloatArray:
    r"""Compute the attention scores :math:`Z = s \, Q K^\top`.

    Parameters
    ----------
    query, key:
        Finite arrays of shape ``(..., T, d_k)`` and ``(..., S, d_k)`` with equal
        dtype. Leading dimensions follow NumPy broadcasting rules.
    scale:
        Positive factor ``s``. ``None`` selects ``1 / sqrt(d_k)`` as in Vaswani et al.
        (2017); ``1.0`` gives unscaled dot-product attention.

    Returns
    -------
    Array of shape ``(..., T, S)`` in the *accumulation* dtype: float32 for float16
    inputs, since scores are unbounded and may exceed the float16 range. Scores that
    overflow the accumulation dtype are returned as non-finite values.

    Notes
    -----
    Time ``O(B * T * S * d_k)``, memory ``O(B * T * S)``.
    """
    q = as_float_array(query, "query")
    k = as_float_array(key, "key")
    work_dtype = accumulation_dtype(require_same_dtype(query=q, key=k))
    for name, array in (("query", q), ("key", k)):
        if array.ndim < 2:
            raise ValueError(
                f"{name} must have shape (..., length, d_k), got {array.shape}"
            )
    d_k = q.shape[-1]
    if d_k == 0 or k.shape[-1] != d_k:
        raise ValueError(
            "query and key must share a non-zero last dimension d_k, "
            f"got {q.shape} and {k.shape}"
        )
    _broadcast_batch(query=q, key=k)
    require_finite(q, "query")
    require_finite(k, "key")

    return compute_scores(
        q.astype(work_dtype, copy=False),
        k.astype(work_dtype, copy=False),
        scale_factor(scale, d_k),
    )


def scaled_dot_product_attention(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    scale: float | None = None,
) -> AttentionResult:
    r"""Compute scaled dot-product attention (Vaswani et al., 2017, Eq. 1).

    .. math:: \mathrm{Attention}(Q, K, V)
              = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V

    Parameters
    ----------
    query, key, value:
        Finite arrays of shape ``(..., T, d_k)``, ``(..., S, d_k)`` and
        ``(..., S, d_v)`` with equal dtype. Leading dimensions broadcast.
    mask:
        Optional boolean mask broadcastable to the shape ``(..., T, S)`` of the
        scores; ``True`` means the query may attend to the key. A query whose keys are
        all masked receives zero weights and a zero output.
    scale:
        Score multiplier; ``None`` selects ``1 / sqrt(d_k)``.

    Returns
    -------
    :class:`AttentionResult` with ``output`` of shape ``(..., T, d_v)`` and
    ``weights`` of shape ``(..., T, S)``, both in the input dtype. For float16 inputs
    the output is computed from the unrounded float32 weights.

    Raises
    ------
    TypeError
        For unsupported or mixed dtypes and for non-boolean masks.
    ValueError
        For inconsistent shapes or NaN / infinite inputs, masked positions included.
    FloatingPointError
        If finite inputs produce an unmasked score that overflows the accumulation dtype.

    Notes
    -----
    Time ``O(B * T * S * (d_k + d_v))``. Memory ``O(B * T * S)`` for scores and weights
    in addition to the ``O(B * T * d_v)`` output.
    """
    return forward_pass(query, key, value, mask, scale)[0]


# The functions below hold the arithmetic shared by all mechanisms and their backward
# passes. They are not part of the public interface.


def forward_pass(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    mask: ArrayLike | None,
    scale: float | None,
) -> tuple[AttentionResult, FloatArray]:
    """Validate the operands and return the result and the *unrounded* weights.

    The second element has the accumulation dtype. For float32 and float64 it is the same
    array as the weights of the result.
    """
    q = as_float_array(query, "query")
    k = as_float_array(key, "key")
    v = as_float_array(value, "value")
    dtype = require_same_dtype(query=q, key=k, value=v)
    if v.ndim < 2:
        raise ValueError(f"value must have shape (..., S, d_v), got {v.shape}")

    scores = dot_product_scores(q, k, scale=scale)
    if v.shape[-2] != k.shape[-2]:
        raise ValueError(
            f"key and value must share the length S, got {k.shape} and {v.shape}"
        )
    _broadcast_batch(query=q, key=k, value=v)
    require_finite(v, "value")
    if mask is not None:
        broadcast_mask(mask, scores.shape)
        mask = as_mask(mask)
    result = attend(scores, v.astype(scores.dtype, copy=False), mask, dtype)
    return result, scores  # attend has replaced the scores by the weights


def scale_factor(scale: float | None, d_k: int) -> float:
    """Return ``1 / sqrt(d_k)`` for ``None``, otherwise ``scale`` after validation."""
    if scale is None:
        return 1.0 / math.sqrt(d_k)
    factor = float(scale)
    if not (math.isfinite(factor) and factor > 0.0):
        raise ValueError(f"scale must be positive and finite, got {scale}")
    return factor


def compute_scores(q: FloatArray, k: FloatArray, factor: float) -> FloatArray:
    """Return ``factor * q k^T`` as a new array.

    A factor below one is applied to the queries, so that the product cannot overflow
    unless the scaled score does. A larger factor is applied to the product.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if factor < 1.0:
            return np.matmul(q * factor, np.swapaxes(k, -1, -2))
        scores = np.matmul(q, np.swapaxes(k, -1, -2))
        if factor != 1.0:
            scores *= factor
    return scores


def softmax_in_place(
    work: FloatArray, axis: int, excluded: BoolArray | None = None
) -> None:
    """Overwrite ``work`` with its softmax over the entries not in ``excluded``.

    ``excluded`` only needs to broadcast to ``work``. Excluded entries and ``-inf``
    entries stay ``-inf`` under the shift, and their exponential is zero.
    """
    # Overflow in the shift yields -inf, whose exponential is the correct limit 0.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if excluded is not None:
            np.copyto(work, -np.inf, where=excluded)
        peak = np.max(work, axis=axis, keepdims=True, initial=-np.inf)
        work -= np.where(peak == -np.inf, 0.0, peak)
        np.exp(work, out=work)
        total = work.sum(axis=axis, keepdims=True)
        work /= np.where(total == 0.0, 1.0, total)


def attend(
    scores: FloatArray, v: FloatArray, mask: BoolArray | None, dtype: np.dtype
) -> AttentionResult:
    """Return ``softmax(scores) v`` rounded to ``dtype``.

    Expects validated operands in the accumulation dtype. Overwrites ``scores`` with the
    unrounded weights.
    """
    normalize_scores(scores, None if mask is None else ~mask)
    output = weighted_sum(scores, v)
    return AttentionResult(
        output=round_result(output, dtype, "attention output"),
        weights=round_result(scores, dtype, "attention weights"),
    )


def normalize_scores(scores: FloatArray, excluded: BoolArray | None) -> None:
    """Overwrite scores ``(..., S)`` with the attention weights.

    ``excluded`` broadcasts to ``scores``. Raises ``FloatingPointError`` if a score that is not
    excluded overflowed.
    """
    usable = np.isfinite(scores)
    if excluded is not None:
        usable |= excluded
    if not usable.all():
        raise FloatingPointError(
            f"attention scores overflowed the range of {scores.dtype}"
        )
    del usable
    softmax_in_place(scores, -1, excluded)


def weighted_sum(weights: FloatArray, v: FloatArray) -> FloatArray:
    """Return ``weights @ v`` in the accumulation dtype."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        output = np.matmul(weights, v)
    # The exact output is a convex combination of the rows of v and hence bounded by the
    # largest finite number. An infinity can only stem from weights summing to 1 + eps.
    limit = np.finfo(output.dtype).max
    np.clip(output, -limit, limit, out=output)
    return output


def _broadcast_batch(**arrays: FloatArray) -> tuple[int, ...]:
    """Return the broadcast batch shape of ``arrays`` or raise ``ValueError``."""
    try:
        return np.broadcast_shapes(*(array.shape[:-2] for array in arrays.values()))
    except ValueError as error:
        listing = ", ".join(f"{name}={a.shape}" for name, a in arrays.items())
        raise ValueError(f"batch dimensions do not broadcast: {listing}") from error
