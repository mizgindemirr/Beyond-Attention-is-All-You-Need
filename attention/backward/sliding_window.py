r"""Backward pass of the local sliding-window attention function.

The banded weights ``P`` have shape ``(T, W)``: entry ``(t, j)`` belongs to query ``t`` and
key ``s = t - left + j``. The gradients of the weights, scores and queries only involve
the window of each query and are evaluated like the forward pass.

A key takes part in up to ``W`` overlapping windows, so its gradient collects one term per
window:

.. math::
    \frac{\partial L}{\partial K_s} = s_c \sum_{t = s - right}^{s + left}
        \frac{\partial L}{\partial Z_{ts}} \, Q_t, \qquad
    \frac{\partial L}{\partial V_s} = \sum_{t = s - right}^{s + left} P_{ts} \, G_t ,

with the score multiplier :math:`s_c`. The queries that see key ``s`` form a window
themselves, with the two extents exchanged. The transpose of a banded matrix is a banded
matrix, and after transposing the band the sums have the form of the forward pass. No
``T x T`` array and no array of all ``T x W`` key gradients is created.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import FloatArray
from attention.backward._contraction import as_upstream_gradient, contract
from attention.backward.scaled_dot_product import (
    AttentionContext,
    AttentionGradients,
    round_gradients,
)
from attention.backward.softmax import apply_jacobian
from attention.functional import AttentionResult, scale_factor
from attention.sliding_window import (
    dense_forward_pass,
    local_forward_pass,
    window_extent,
    windows,
)


@dataclass(frozen=True, eq=False)
class SlidingWindowContext(AttentionContext):
    """Context of the local implementation.

    The fields are those of :class:`AttentionContext`, but ``weights`` is the unrounded
    band ``(..., T, W)``. ``left`` and ``right`` are the reach of the window.
    """

    left: int
    right: int


def sliding_window_attention_forward(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    window_size: int,
    *,
    causal: bool,
    key_padding_mask: ArrayLike | None = None,
    scale: float | None = None,
) -> tuple[AttentionResult, SlidingWindowContext]:
    """Evaluate :func:`attention.sliding_window_attention` and keep its context."""
    q, k, v = np.asarray(query), np.asarray(key), np.asarray(value)
    result, weights = local_forward_pass(
        q, k, v, window_size, causal, key_padding_mask, scale
    )
    left, right = window_extent(window_size, causal)
    factor = scale_factor(scale, q.shape[-1])
    return result, SlidingWindowContext(q, k, v, weights, factor, left, right)


def sliding_window_attention_dense_forward(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    window_size: int,
    *,
    causal: bool,
    key_padding_mask: ArrayLike | None = None,
    scale: float | None = None,
) -> tuple[AttentionResult, AttentionContext]:
    """Evaluate :func:`attention.sliding_window_attention_dense` and keep its context.

    The context is that of full attention with a banded mask. Its backward pass is
    :func:`~attention.backward.scaled_dot_product_attention_backward`, which serves as the
    reference for the local one.
    """
    q, k, v = np.asarray(query), np.asarray(key), np.asarray(value)
    result, weights = dense_forward_pass(
        q, k, v, window_size, causal, key_padding_mask, scale
    )
    factor = scale_factor(scale, q.shape[-1])
    return result, AttentionContext(q, k, v, weights, factor)


def sliding_window_attention_backward(
    context: SlidingWindowContext, grad_output: ArrayLike
) -> AttentionGradients:
    """Return the gradients for ``grad_output`` of shape ``(..., T, d_v)``.

    ``scores`` and ``weights`` of the result are bands ``(..., T, W)``. Entries for keys
    that do not exist are zero.

    Notes
    -----
    Time ``O(B*T*W*(d_k + d_v))`` and memory ``O(B*T*W + B*(T + W)*(d_k + d_v))``.
    """
    gradient = as_upstream_gradient(grad_output, context.output_shape, context.dtype)
    result = sliding_window_backward(context, gradient)
    return round_gradients(result, context.dtype)


def sliding_window_backward(
    context: SlidingWindowContext, gradient: FloatArray
) -> AttentionGradients:
    """Unrounded backward pass; ``gradient`` has the accumulation dtype."""
    p, left, right = context.weights, context.left, context.right
    q, k, v = (
        a.astype(p.dtype, copy=False)
        for a in (context.query, context.key, context.value)
    )
    if p.shape[-2] == 0:
        empty = np.zeros_like(p)
        return AttentionGradients(*map(np.zeros_like, (q, k, v)), empty, empty.copy())

    def one_query(shape: tuple[int, ...]) -> tuple[int, ...]:
        """Insert the axis of length one that makes every position its own sequence."""
        return (*shape[:-1], 1, shape[-1])

    def from_scores(
        band: FloatArray, x: FloatArray, reach: tuple[int, int], shape: tuple[int, ...]
    ) -> FloatArray:
        """Return ``factor * band x windows(x)`` for a gradient of the given shape.

        A factor below one is applied before the product, which cannot overflow then. It
        multiplies ``x``: scaling the windows would turn the view into a ``T x W x d`` array.
        """
        small, large = min(context.factor, 1.0), max(context.factor, 1.0)
        view = windows(small * x, *reach)
        return large * contract(band[..., np.newaxis], view, one_query(shape))

    # In every product the position axis T is a batch axis. (T, W) x (T, W, d) -> (T, d).
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        grad_weights = contract(
            gradient[..., np.newaxis],  # (..., T, d_v, 1)
            np.swapaxes(windows(v, left, right), -1, -2),  # (..., T, d_v, W)
            one_query(p.shape),
        ).reshape(p.shape)
        grad_scores = apply_jacobian(p, grad_weights)
        grad_query = from_scores(grad_scores, k, (left, right), q.shape)
        grad_key = from_scores(
            transpose_band(grad_scores, left, right), q, (right, left), k.shape
        )
        grad_value = contract(
            transpose_band(p, left, right)[..., np.newaxis],
            windows(gradient, right, left),
            one_query(v.shape),
        )
    return AttentionGradients(
        query=grad_query.reshape(q.shape),
        key=grad_key.reshape(k.shape),
        value=grad_value.reshape(v.shape),
        scores=grad_scores,
        weights=grad_weights,
    )


def transpose_band(band: FloatArray, left: int, right: int) -> FloatArray:
    """Transpose a banded matrix without leaving the band layout.

    Entry ``(t, j)`` of ``band`` ``(..., T, W)`` is the matrix element ``(t, t - left + j)``.
    Entry ``(s, i)`` of the result is the element ``(s - right + i, s)``, i.e. the band of
    the transposed matrix, which reaches ``right`` to the left and ``left`` to the right.
    Elements outside of the matrix are zero. Time and memory ``O(B*T*W)``.
    """
    length, width = band.shape[-2:]
    padding = [(0, 0)] * (band.ndim - 2) + [(right, left), (0, 0)]
    offsets = np.arange(width)
    rows = np.arange(length)[:, np.newaxis] + offsets  # shifted by the padding
    return np.pad(band, padding)[..., rows, width - 1 - offsets]
