"""Multi-query attention: independent query heads, one shared key/value head."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._heads import (
    initialize_shared_kv_projections,
    layer_mask,
    merge_heads,
    split_heads,
    validate_num_heads,
    validate_shared_kv_projections,
)
from attention._numerics import FloatArray, Kernel
from attention.functional import AttentionResult, scaled_dot_product_attention
from attention.projections import LinearProjection


@dataclass(frozen=True, eq=False)
class MultiQueryAttention:
    r"""Multi-query attention (Shazeer, 2019).

    .. math::
        \mathrm{MultiQuery}(X, Y) &= [H_1; \ldots; H_h] \, W_O \\
        H_i &= \mathrm{Attention}(X W_Q^{(i)}, Y W_K, Y W_V)

    All query heads attend to the same keys and values. These are computed and stored
    once and enter the score and output products by broadcasting; they are never
    replicated per head.

    Attributes
    ----------
    query:
        Projection ``d_q -> h*d_k`` holding the query matrices of all heads side by side.
    key, value:
        Shared projections ``d_s -> d_k`` and ``d_s -> d_v``.
    output:
        Projection ``h*d_v -> d_out``.
    num_heads:
        Number of query heads ``h``.
    causal:
        If true, position ``t`` attends only to positions ``s <= t``. Restricted to
        self-attention.
    """

    query: LinearProjection
    key: LinearProjection
    value: LinearProjection
    output: LinearProjection
    num_heads: int
    causal: bool = False

    def __post_init__(self) -> None:
        heads = validate_num_heads(self.num_heads)
        object.__setattr__(self, "num_heads", heads)
        validate_shared_kv_projections(
            self.query, self.key, self.value, self.output, heads, 1
        )

    @classmethod
    def initialize(
        cls,
        d_model: int,
        num_heads: int,
        rng: np.random.Generator,
        *,
        d_source: int | None = None,
        d_k: int | None = None,
        d_v: int | None = None,
        causal: bool = False,
        bias: bool = False,
        dtype: DTypeLike = np.float32,
    ) -> MultiQueryAttention:
        """Create a layer with Glorot-uniform weights, drawing ``W_Q, W_K, W_V, W_O``.

        ``d_k`` and ``d_v`` are dimensions per head and default to
        ``d_model / num_heads``; ``d_source`` defaults to ``d_model``.
        """
        heads = validate_num_heads(num_heads)
        projections = initialize_shared_kv_projections(
            d_model, heads, 1, rng, d_source, d_k, d_v, bias, dtype
        )
        return cls(*projections, num_heads=heads, causal=causal)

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
        ``(..., T, d_out)`` and the weights ``(..., h, T, S)``.

        Notes
        -----
        Keys and values take ``B*S*(d_k + d_v)`` elements instead of
        ``B*h*S*(d_k + d_v)``. The scores still take ``B*h*T*S`` elements. Time is
        ``O(B*(T*d_q*h*d_k + S*d_s*(d_k + d_v) + h*T*S*(d_k + d_v) + T*h*d_v*d_out))``.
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
        )
        heads, weights = attention(query, key, value, mask)
        return AttentionResult(self._merge(heads), weights)

    def _project(
        self, x: ArrayLike, source: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return queries, keys and values, shaped for the attention function."""
        origin = x if source is None else source
        return (
            split_heads(self.query(x), self.num_heads),  # (..., h, T, d_k)
            self.key(origin)[..., np.newaxis, :, :],  # (..., 1, S, d_k)
            self.value(origin)[..., np.newaxis, :, :],  # (..., 1, S, d_v)
        )

    def _merge(self, heads: FloatArray) -> FloatArray:
        """Map the output of the attention function to the layer output."""
        return self.output(merge_heads(heads))
