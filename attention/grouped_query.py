"""Grouped-query attention: query heads share key/value heads in groups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from attention._heads import (
    initialize_shared_kv_projections,
    layer_mask,
    merge_heads,
    split_heads,
    validate_kv_heads,
    validate_num_heads,
    validate_shared_kv_projections,
)
from attention._numerics import FloatArray, Kernel
from attention.functional import AttentionResult, scaled_dot_product_attention
from attention.projections import LinearProjection


def kv_head_assignment(num_heads: int, num_kv_heads: int) -> NDArray[np.intp]:
    """Return the key/value head used by every query head.

    Query head ``i`` uses key/value head ``i // (num_heads / num_kv_heads)``, so groups
    are contiguous and of equal size. For example, ``(6, 2)`` gives ``0 0 0 1 1 1``.
    """
    heads = validate_num_heads(num_heads)
    groups = validate_kv_heads(num_kv_heads, heads)
    return np.arange(heads) // (heads // groups)


@dataclass(frozen=True, eq=False)
class GroupedQueryAttention:
    r"""Grouped-query attention (Ainslie et al., 2023).

    With ``h`` query heads, ``g`` key/value heads and ``r = h / g``,

    .. math::
        \mathrm{GroupedQuery}(X, Y) &= [H_0; \ldots; H_{h-1}] \, W_O \\
        H_i &= \mathrm{Attention}(X W_Q^{(i)}, Y W_K^{(\lfloor i/r \rfloor)},
               Y W_V^{(\lfloor i/r \rfloor)})

    ``g = h`` is multi-head attention and ``g = 1`` is multi-query attention. Keys and
    values are stored once per group and broadcast over the ``r`` query heads.

    Attributes
    ----------
    query:
        Projection ``d_q -> h*d_k`` holding the query matrices of all heads side by side.
    key, value:
        Projections ``d_s -> g*d_k`` and ``d_s -> g*d_v``, one block per group.
    output:
        Projection ``h*d_v -> d_out``.
    num_heads, num_kv_heads:
        ``h`` and ``g``; ``g`` must divide ``h``.
    causal:
        If true, position ``t`` attends only to positions ``s <= t``. Restricted to
        self-attention.
    """

    query: LinearProjection
    key: LinearProjection
    value: LinearProjection
    output: LinearProjection
    num_heads: int
    num_kv_heads: int
    causal: bool = False

    def __post_init__(self) -> None:
        heads = validate_num_heads(self.num_heads)
        groups = validate_kv_heads(self.num_kv_heads, heads)
        object.__setattr__(self, "num_heads", heads)
        object.__setattr__(self, "num_kv_heads", groups)
        validate_shared_kv_projections(
            self.query, self.key, self.value, self.output, heads, groups
        )

    @classmethod
    def initialize(
        cls,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        rng: np.random.Generator,
        *,
        d_source: int | None = None,
        d_k: int | None = None,
        d_v: int | None = None,
        causal: bool = False,
        bias: bool = False,
        dtype: DTypeLike = np.float32,
    ) -> GroupedQueryAttention:
        """Create a layer with Glorot-uniform weights, drawing ``W_Q, W_K, W_V, W_O``.

        ``d_k`` and ``d_v`` are dimensions per head and default to
        ``d_model / num_heads``; ``d_source`` defaults to ``d_model``.
        """
        heads = validate_num_heads(num_heads)
        groups = validate_kv_heads(num_kv_heads, heads)
        projections = initialize_shared_kv_projections(
            d_model, heads, groups, rng, d_source, d_k, d_v, bias, dtype
        )
        return cls(*projections, num_heads=heads, num_kv_heads=groups, causal=causal)

    @property
    def num_parameters(self) -> int:
        """Number of weights and biases."""
        projections = (self.query, self.key, self.value, self.output)
        return sum(p.num_parameters for p in projections)

    def __call__(
        self,
        x: ArrayLike,
        source: ArrayLike | None = None,
        *,
        key_padding_mask: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> AttentionResult:
        """Attend from ``x`` ``(..., T, d_q)`` to ``source`` ``(..., S, d_s)``.

        Arguments, masks and results are those of
        :class:`~attention.multi_head.MultiHeadAttention`: the output has shape
        ``(..., T, d_out)`` and the weights ``(..., h, T, S)`` in query-head order.

        Notes
        -----
        Keys and values take ``B*g*S*(d_k + d_v)`` elements. The scores take
        ``B*h*T*S`` elements for every ``g``. Time is
        ``O(B*(T*d_q*h*d_k + S*d_s*g*(d_k + d_v) + h*T*S*(d_k + d_v) + T*h*d_v*d_out))``.
        """
        return self._forward(
            x, source, key_padding_mask, attention_mask, scaled_dot_product_attention
        )

    def _forward(
        self,
        x: ArrayLike,
        source: ArrayLike | None,
        key_padding_mask: ArrayLike | None,
        attention_mask: ArrayLike | None,
        attention: Kernel,
    ) -> AttentionResult:
        """Evaluate the layer with ``attention`` as its attention function."""
        query, key, value = self._project(x, source)
        mask = layer_mask(
            query.shape[-2],
            self.causal,
            source is not None,
            key_padding_mask,
            attention_mask,
            head_axes=2,
        )
        heads, weights = attention(query, key, value, mask)
        return AttentionResult(self._merge(heads), merge_groups(weights))

    def _project(
        self, x: ArrayLike, source: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return queries, keys and values, shaped for the attention function."""
        origin = x if source is None else source
        groups, per_group = self.num_kv_heads, self.num_heads // self.num_kv_heads
        queries = split_heads(self.query(x), self.num_heads)
        *batch, _, length, d_k = queries.shape
        return (
            queries.reshape(*batch, groups, per_group, length, d_k),
            # (..., g, 1, S, d): broadcast over the query heads of a group
            split_heads(self.key(origin), groups)[..., np.newaxis, :, :],
            split_heads(self.value(origin), groups)[..., np.newaxis, :, :],
        )

    def _merge(self, heads: FloatArray) -> FloatArray:
        """Map the output of the attention function to the layer output."""
        return self.output(merge_heads(merge_groups(heads)))


def merge_groups(x: NDArray) -> NDArray:
    """Return a view of ``(..., g, r, T, d)`` with shape ``(..., g*r, T, d)``."""
    *batch, groups, per_group, length, features = x.shape
    return x.reshape(*batch, groups * per_group, length, features)
