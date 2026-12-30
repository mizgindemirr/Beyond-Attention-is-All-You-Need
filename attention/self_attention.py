"""Single-head self-attention, optionally causal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import FloatArray, Kernel
from attention.functional import AttentionResult, scaled_dot_product_attention
from attention.masking import causal_mask, combine_masks, expand_key_padding_mask
from attention.projections import QKVProjection


@dataclass(frozen=True, eq=False)
class SelfAttention:
    r"""Single-head self-attention: queries, keys and values come from one sequence.

    .. math:: \mathrm{SelfAttention}(X)
              = \mathrm{Attention}(X W_Q, X W_K, X W_V)

    There is no output projection: in the original architecture ``W_O`` belongs to
    multi-head attention, see :class:`~attention.multi_head.MultiHeadAttention`.

    Attributes
    ----------
    projection:
        The ``W_Q``, ``W_K`` and ``W_V`` projections, all with input dimension
        ``d_model``.
    causal:
        If true, position ``t`` attends only to positions ``s <= t``.
    """

    projection: QKVProjection
    causal: bool = False

    def __post_init__(self) -> None:
        if self.projection.query.d_in != self.projection.key.d_in:
            raise ValueError(
                "self-attention requires equal query and source dimensions, got "
                f"{self.projection.query.d_in} and {self.projection.key.d_in}"
            )

    @classmethod
    def initialize(
        cls,
        d_model: int,
        d_k: int,
        d_v: int,
        rng: np.random.Generator,
        *,
        causal: bool = False,
        bias: bool = False,
        dtype: DTypeLike = np.float32,
    ) -> SelfAttention:
        """Create a layer with Glorot-uniform projections drawn from ``rng``."""
        projection = QKVProjection.initialize(
            d_model, d_model, d_k, d_v, rng, bias=bias, dtype=dtype
        )
        return cls(projection, causal=causal)

    def __call__(
        self,
        x: ArrayLike,
        *,
        key_padding_mask: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> AttentionResult:
        """Apply self-attention to ``x`` of shape ``(..., T, d_model)``.

        Parameters
        ----------
        key_padding_mask:
            Boolean ``(..., T)`` array, ``True`` for real tokens. Padding is excluded
            as a *key* only; outputs at padded query positions are still computed.
        attention_mask:
            Boolean array broadcastable to ``(..., T, T)``.

        Returns
        -------
        Output ``(..., T, d_v)`` and weights ``(..., T, T)``. The causal, padding and
        attention masks are combined by logical AND.

        Notes
        -----
        Time ``O(B*T*d_model*(d_k + d_v) + B*T^2*(d_k + d_v))``; memory
        ``O(B*T^2 + B*T*(d_k + d_v))``.
        """
        return self._forward(
            x, key_padding_mask, attention_mask, scaled_dot_product_attention
        )

    def _forward(
        self,
        x: ArrayLike,
        key_padding_mask: ArrayLike | None,
        attention_mask: ArrayLike | None,
        attention: Kernel,
    ) -> AttentionResult:
        """Evaluate the layer with ``attention`` as its attention function."""
        query, key, value = self._project(x, None)
        mask = combine_masks(
            causal_mask(query.shape[-2]) if self.causal else None,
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
        if source is not None:
            raise ValueError("self-attention takes no source sequence")
        return self.projection(x, x)

    def _merge(self, heads: FloatArray) -> FloatArray:
        """Map the output of the attention function to the layer output."""
        return heads
