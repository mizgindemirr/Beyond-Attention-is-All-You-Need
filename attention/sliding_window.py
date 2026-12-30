"""Sliding-window self-attention: a dense reference and a local implementation.

Window definition
-----------------
Query ``t`` may attend to the keys ``t - left <= s <= t + right`` that exist, where

* causal: ``left = w - 1`` and ``right = 0``, i.e. the last ``w`` tokens including ``t``;
* bidirectional: ``left = right = w / 2`` for even ``w``, i.e. ``w`` neighbours and the
  token itself, as in Longformer (Beltagy et al., 2020).

The *band width* ``left + 1 + right`` is ``w`` or ``w + 1``. Near the sequence boundaries
the window is truncated; it is neither shifted nor wrapped.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike

from attention._heads import merge_heads, split_heads
from attention._numerics import (
    BoolArray,
    FloatArray,
    Kernel,
    accumulation_dtype,
    as_float_array,
    require_finite,
    require_same_dtype,
)
from attention.functional import (
    AttentionResult,
    attend,
    compute_scores,
    forward_pass,
    scale_factor,
)
from attention.masking import as_mask, combine_masks, expand_key_padding_mask
from attention.multi_head import MultiHeadAttention


def window_extent(window_size: int, causal: bool) -> tuple[int, int]:
    """Return ``(left, right)``, the reach of the window on both sides of a query."""
    size = operator.index(window_size)
    if causal:
        if size < 1:
            raise ValueError(f"a causal window_size must be positive, got {size}")
        return size - 1, 0
    if size < 2 or size % 2 != 0:
        raise ValueError(
            f"a bidirectional window_size must be even and positive, got {size}"
        )
    return size // 2, size // 2


def sliding_window_mask(length: int, window_size: int, *, causal: bool) -> BoolArray:
    """Return the dense ``(length, length)`` attention mask of the window.

    Time and memory are ``O(length**2)``.
    """
    size = operator.index(length)
    if size < 0:
        raise ValueError(f"length must be non-negative, got {size}")
    left, right = window_extent(window_size, causal)
    return np.tri(size, k=right, dtype=np.bool_) & ~np.tri(
        size, k=-left - 1, dtype=np.bool_
    )


def sliding_window_attention_dense(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    window_size: int,
    *,
    causal: bool,
    key_padding_mask: ArrayLike | None = None,
    scale: float | None = None,
) -> AttentionResult:
    """Reference implementation: full attention with a banded mask.

    Takes the arguments of :func:`sliding_window_attention`. All ``T * T`` scores are
    computed, so time is ``O(B*T^2*(d_k + d_v))`` and memory ``O(B*T^2)`` regardless of
    the window. The weights have shape ``(..., T, T)``.
    """
    return dense_forward_pass(
        query, key, value, window_size, causal, key_padding_mask, scale
    )[0]


def dense_forward_pass(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    window_size: int,
    causal: bool,
    key_padding_mask: ArrayLike | None,
    scale: float | None,
) -> tuple[AttentionResult, FloatArray]:
    """Return the dense result and the unrounded weights ``(..., T, T)``."""
    q, k, v = (as_float_array(a, n) for a, n in _named(query, key, value))
    _validate_shapes(q, k, v)
    mask = combine_masks(
        sliding_window_mask(q.shape[-2], window_size, causal=causal),
        None if key_padding_mask is None else expand_key_padding_mask(key_padding_mask),
    )
    return forward_pass(q, k, v, mask, scale)


def sliding_window_attention(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    window_size: int,
    *,
    causal: bool,
    key_padding_mask: ArrayLike | None = None,
    scale: float | None = None,
) -> AttentionResult:
    """Local implementation: compute only the scores inside the window.

    Keys and values are zero-padded at the sequence boundaries, and overlapping windows
    are formed as strided views, so they are not copied per query. No array of size
    ``T * T`` is created.

    Parameters
    ----------
    query, key, value:
        Finite arrays ``(..., T, d_k)``, ``(..., T, d_k)`` and ``(..., T, d_v)`` with
        equal dtype and a common length ``T``. Leading dimensions broadcast.
    window_size:
        Window size ``w``; see the module docstring. It may exceed ``T``, but the cost
        depends on ``w``, not on ``min(w, T)``.
    causal:
        Selects the causal or the bidirectional window.
    key_padding_mask:
        Boolean array broadcastable to the shape ``(..., T)`` of the keys without their
        last axis; ``True`` marks real tokens. For inputs with a head axis its shape must
        be ``(B, 1, T)``.
    scale:
        Score multiplier; ``None`` selects ``1 / sqrt(d_k)``.

    Returns
    -------
    Output ``(..., T, d_v)`` and *banded* weights ``(..., T, W)`` with band width ``W``.
    Entry ``(t, j)`` is the weight of key ``t - left + j`` and is zero if that key does
    not exist; :func:`band_to_dense` restores the ``(..., T, T)`` layout. A query without
    an admissible key has zero weights and a zero output.

    Notes
    -----
    Time ``O(B*T*W*(d_k + d_v))``. Memory ``O(B*T*W)`` for scores and weights and
    ``O(B*(T + W)*(d_k + d_v))`` for the padded keys and values.
    """
    return local_forward_pass(
        query, key, value, window_size, causal, key_padding_mask, scale
    )[0]


def local_forward_pass(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    window_size: int,
    causal: bool,
    key_padding_mask: ArrayLike | None,
    scale: float | None,
) -> tuple[AttentionResult, FloatArray]:
    """Return the local result and the unrounded banded weights ``(..., T, W)``."""
    q, k, v = (as_float_array(a, n) for a, n in _named(query, key, value))
    dtype = _validate_shapes(q, k, v)
    left, right = window_extent(window_size, causal)
    band = left + 1 + right
    factor = scale_factor(scale, q.shape[-1])
    for array, name in _named(q, k, v):
        require_finite(array, name)

    length = q.shape[-2]
    valid = np.ones(length, dtype=np.bool_)
    if key_padding_mask is not None:
        padding = as_mask(key_padding_mask, "key_padding_mask")
        batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2])
        try:
            valid = np.broadcast_to(padding, (*batch, length))
        except ValueError as error:
            raise ValueError(
                f"key_padding_mask of shape {padding.shape} is not broadcastable to "
                f"{(*batch, length)}"
            ) from error
    if length == 0:
        batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2])
        output_batch = np.broadcast_shapes(batch, v.shape[:-2])
        result = AttentionResult(
            np.zeros((*output_batch, 0, v.shape[-1]), dtype),
            np.zeros((*batch, 0, band), dtype),
        )
        return result, np.zeros((*batch, 0, band), accumulation_dtype(dtype))

    work_dtype = accumulation_dtype(dtype)
    mask = windows(valid[..., np.newaxis], left, right)[..., 0]  # (..., T, W)
    keys = windows(k.astype(work_dtype, copy=False), left, right)  # (..., T, W, d_k)
    values = windows(v.astype(work_dtype, copy=False), left, right)  # (..., T, W, d_v)
    # Every query is a sequence of length one that attends to its own W keys.
    queries = q.astype(work_dtype, copy=False)[..., np.newaxis, :]
    scores = compute_scores(queries, keys, factor)
    output, weights = attend(scores, values, mask[..., np.newaxis, :], dtype)
    # attend has replaced the scores by the unrounded weights
    return AttentionResult(output[..., 0, :], weights[..., 0, :]), scores[..., 0, :]


def band_to_dense(weights: ArrayLike, window_size: int, *, causal: bool) -> FloatArray:
    """Expand banded weights ``(..., T, W)`` to a ``(..., T, T)`` matrix."""
    band = as_float_array(weights, "weights")
    left, right = window_extent(window_size, causal)
    if band.ndim < 2 or band.shape[-1] != left + 1 + right:
        raise ValueError(
            f"weights must have shape (..., T, {left + 1 + right}), got {band.shape}"
        )
    length = band.shape[-2]
    keys = np.arange(length)[:, np.newaxis] + np.arange(-left, right + 1)
    rows, columns = np.nonzero((keys >= 0) & (keys < length))
    dense = np.zeros((*band.shape[:-1], length), dtype=band.dtype)
    dense[..., rows, keys[rows, columns]] = band[..., rows, columns]
    return dense


@dataclass(frozen=True, eq=False)
class SlidingWindowAttention:
    """Multi-head self-attention restricted to a sliding window.

    Uses the projections, the head layout and the ``causal`` flag of ``attention``.

    Attributes
    ----------
    attention:
        The multi-head layer whose attention is restricted.
    window_size:
        Window size ``w``; see the module docstring.
    local:
        If true, use the local implementation and return banded weights
        ``(..., h, T, W)``; otherwise the dense reference with ``(..., h, T, T)``.
    """

    attention: MultiHeadAttention
    window_size: int
    local: bool = True

    def __post_init__(self) -> None:
        window_extent(self.window_size, self.attention.causal)

    @property
    def num_parameters(self) -> int:
        """Number of weights and biases; equal to that of ``attention``."""
        return self.attention.num_parameters

    def __call__(
        self, x: ArrayLike, *, key_padding_mask: ArrayLike | None = None
    ) -> AttentionResult:
        """Apply windowed self-attention to ``x`` of shape ``(..., T, d_model)``.

        ``key_padding_mask`` has shape ``(..., T)`` with ``True`` for real tokens.
        """
        return self._forward(
            x,
            key_padding_mask,
            sliding_window_attention if self.local else sliding_window_attention_dense,
        )

    def _forward(
        self, x: ArrayLike, key_padding_mask: ArrayLike | None, attention: Kernel
    ) -> AttentionResult:
        """Evaluate the layer with ``attention`` as its attention function."""
        layer = self.attention
        query, key, value = (
            split_heads(a, layer.num_heads) for a in layer.projection(x, x)
        )
        padding = None
        if key_padding_mask is not None:
            # (..., T) -> (..., 1, T): share the mask across heads.
            padding = expand_key_padding_mask(key_padding_mask)
        heads, weights = attention(
            query,
            key,
            value,
            self.window_size,
            causal=layer.causal,
            key_padding_mask=padding,
        )
        return AttentionResult(layer.output_projection(merge_heads(heads)), weights)


def _named(
    query: ArrayLike, key: ArrayLike, value: ArrayLike
) -> tuple[tuple[ArrayLike, str], ...]:
    return (query, "query"), (key, "key"), (value, "value")


def _validate_shapes(q: FloatArray, k: FloatArray, v: FloatArray) -> np.dtype:
    """Validate operands of windowed self-attention and return their dtype."""
    dtype = require_same_dtype(query=q, key=k, value=v)
    if min(q.ndim, k.ndim, v.ndim) < 2:
        raise ValueError(
            "query, key and value must have shape (..., T, d), "
            f"got {q.shape}, {k.shape} and {v.shape}"
        )
    if not q.shape[-2] == k.shape[-2] == v.shape[-2]:
        raise ValueError(
            "sliding-window attention requires equal sequence lengths, "
            f"got {q.shape}, {k.shape} and {v.shape}"
        )
    if q.shape[-1] == 0 or q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "query and key must share a non-zero last dimension d_k, "
            f"got {q.shape} and {k.shape}"
        )
    try:
        np.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    except ValueError as error:
        raise ValueError(
            f"batch dimensions do not broadcast: {q.shape}, {k.shape} and {v.shape}"
        ) from error
    return dtype


def windows(x: np.ndarray, left: int, right: int) -> np.ndarray:
    """Return a view ``(..., T, W, d)`` of the windows of ``x`` ``(..., T, d)``.

    ``x`` is copied once into an array padded with zeros (``False`` for masks).
    """
    padding = [(0, 0)] * (x.ndim - 2) + [(left, right), (0, 0)]
    view = sliding_window_view(np.pad(x, padding), left + 1 + right, axis=-2)
    return np.swapaxes(view, -1, -2)
