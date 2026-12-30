"""Single-head cross-attention between two sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import FloatArray, Kernel
from attention.functional import AttentionResult, scaled_dot_product_attention
from attention.masking import combine_masks, expand_key_padding_mask
from attention.projections import QKVProjection


@dataclass(frozen=True, eq=False)
class CrossAttention:
    r"""Single-head cross-attention: queries from ``x``, keys and values from ``source``.

    .. math:: \mathrm{CrossAttention}(X, Y)
              = \mathrm{Attention}(X W_Q, Y W_K, Y W_V)

    The two sequences may differ in length and feature dimension. As in
    :class:`~attention.self_attention.SelfAttention` there is no output projection.
    """

    projection: QKVProjection

    @classmethod
    def initialize(
        cls,
        d_query: int,
        d_source: int,
        d_k: int,
        d_v: int,
        rng: np.random.Generator,
        *,
        bias: bool = False,
        dtype: DTypeLike = np.float32,
    ) -> CrossAttention:
        """Create a layer with Glorot-uniform projections drawn from ``rng``."""
        return cls(
            QKVProjection.initialize(
                d_query, d_source, d_k, d_v, rng, bias=bias, dtype=dtype
            )
        )

    def __call__(
        self,
        x: ArrayLike,
        source: ArrayLike,
        *,
        key_padding_mask: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> AttentionResult:
        """Attend from ``x`` ``(..., T, d_query)`` to ``source`` ``(..., S, d_source)``.

        Parameters
        ----------
        key_padding_mask:
            Boolean ``(..., S)`` array, ``True`` for real source tokens.
        attention_mask:
            Boolean array broadcastable to ``(..., T, S)``.

        Returns
        -------
        Output ``(..., T, d_v)`` and weights ``(..., T, S)``.

        Notes
        -----
        Time ``O(B*T*d_query*d_k + B*S*d_source*(d_k + d_v) + B*T*S*(d_k + d_v))``;
        memory ``O(B*T*S + B*T*(d_k + d_v) + B*S*(d_k + d_v))``.
        """
        return self._forward(
            x, source, key_padding_mask, attention_mask, scaled_dot_product_attention
        )

    def _forward(
        self,
        x: ArrayLike,
        source: ArrayLike,
        key_padding_mask: ArrayLike | None,
        attention_mask: ArrayLike | None,
        attention: Kernel,
    ) -> AttentionResult:
        """Evaluate the layer with ``attention`` as its attention function."""
        query, key, value = self._project(x, source)
        mask = combine_masks(
            None
            if key_padding_mask is None
            else expand_key_padding_mask(key_padding_mask),
            attention_mask,
        )
        return attention(query, key, value, mask)

    def _project(
        self, x: ArrayLike, source: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return queries, keys and values, shaped for the attention function."""
        if source is None:
            raise ValueError("cross-attention requires a source sequence")
        return self.projection(x, source)

    def _merge(self, heads: FloatArray) -> FloatArray:
        """Map the output of the attention function to the layer output."""
        return heads
