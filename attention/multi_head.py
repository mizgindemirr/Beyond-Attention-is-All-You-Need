"""Multi-head attention for self-, causal and cross-attention."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import FloatArray, require_same_dtype
from attention.functional import AttentionResult, scaled_dot_product_attention
from attention.masking import causal_mask, combine_masks, expand_key_padding_mask
from attention.projections import LinearProjection, QKVProjection


def split_heads(x: FloatArray, num_heads: int) -> FloatArray:
    """Return a view of ``(..., L, h * d)`` with shape ``(..., h, L, d)``."""
    *leading, features = x.shape
    return np.swapaxes(x.reshape(*leading, num_heads, features // num_heads), -2, -3)


def merge_heads(x: FloatArray) -> FloatArray:
    """Concatenate heads: map ``(..., h, L, d)`` to ``(..., L, h * d)``.

    Inverse of :func:`split_heads`. Copies the data.
    """
    *batch, num_heads, length, features = x.shape
    return np.swapaxes(x, -2, -3).reshape(*batch, length, num_heads * features)


@dataclass(frozen=True, eq=False)
class MultiHeadAttention:
    r"""Multi-head attention (Vaswani et al., 2017, Section 3.2.2).

    .. math::
        \mathrm{MultiHead}(X, Y) &= [H_1; \ldots; H_h] \, W_O \\
        H_i &= \mathrm{Attention}(X W_Q^{(i)}, Y W_K^{(i)}, Y W_V^{(i)})

    The matrices of all heads are stored side by side: columns ``i*d_k`` to
    ``(i+1)*d_k - 1`` of ``projection.query.weight`` form the query matrix of head
    ``i``, counted from zero, and likewise for keys and values.

    Attributes
    ----------
    projection:
        Projections with output dimensions ``h*d_k``, ``h*d_k`` and ``h*d_v``.
    output_projection:
        The map ``W_O`` with input dimension ``h*d_v``.
    num_heads:
        Number of heads ``h``.
    causal:
        If true, position ``t`` attends only to positions ``s <= t``. Restricted to
        self-attention.
    """

    projection: QKVProjection
    output_projection: LinearProjection
    num_heads: int
    causal: bool = False

    def __post_init__(self) -> None:
        heads = _validate_num_heads(self.num_heads)
        object.__setattr__(self, "num_heads", heads)
        require_same_dtype(
            projection=self.projection.query.weight,
            output_projection=self.output_projection.weight,
        )
        for name in ("key", "value"):  # QKVProjection ensures that query matches key
            width = getattr(self.projection, name).d_out
            if width % heads != 0:
                raise ValueError(
                    f"{name} projection width {width} is not divisible by "
                    f"num_heads={heads}"
                )
        if self.output_projection.d_in != self.projection.value.d_out:
            raise ValueError(
                "output projection must accept the concatenated heads of width "
                f"{self.projection.value.d_out}, got d_in={self.output_projection.d_in}"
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
    ) -> MultiHeadAttention:
        """Create a layer with Glorot-uniform weights, drawing ``W_Q, W_K, W_V, W_O``.

        Parameters
        ----------
        d_model:
            Feature dimension of the query sequence and of the output.
        d_source:
            Feature dimension of the source sequence. Defaults to ``d_model``.
        d_k, d_v:
            Dimensions *per head*. Each defaults to ``d_model / num_heads`` as in the
            original architecture, which requires divisibility.

        Notes
        -----
        The Glorot limit is computed from the joint matrix of all heads, for example
        ``(d_model, h*d_k)`` for ``W_Q``, not from the slice of one head.
        """
        heads = _validate_num_heads(num_heads)
        if (d_k is None or d_v is None) and d_model % heads != 0:
            raise ValueError(
                f"d_model={d_model} is not divisible by num_heads={heads}; "
                "specify d_k and d_v"
            )
        d_k = d_model // heads if d_k is None else d_k
        d_v = d_model // heads if d_v is None else d_v
        projection = QKVProjection.initialize(
            d_model,
            d_model if d_source is None else d_source,
            heads * d_k,
            heads * d_v,
            rng,
            bias=bias,
            dtype=dtype,
        )
        output_projection = LinearProjection.initialize(
            heads * d_v, d_model, rng, bias=bias, dtype=dtype
        )
        return cls(projection, output_projection, heads, causal=causal)

    def __call__(
        self,
        x: ArrayLike,
        source: ArrayLike | None = None,
        *,
        key_padding_mask: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> AttentionResult:
        """Attend from ``x`` ``(..., T, d_q)`` to ``source`` ``(..., S, d_s)``.

        Parameters
        ----------
        source:
            Sequence providing keys and values. ``None`` selects self-attention.
        key_padding_mask:
            Boolean ``(..., S)`` array, ``True`` for real source tokens.
        attention_mask:
            Boolean array broadcastable to ``(..., T, S)``. It has no head axis and
            applies to every head.

        Returns
        -------
        Output ``(..., T, d_out)`` and the weights of the individual heads
        ``(..., h, T, S)``. A query whose keys are all masked receives zero weights;
        its output is ``W_O`` applied to zero, that is, zero or the output bias.

        Notes
        -----
        With ``d = d_k + d_v`` per head, time is
        ``O(B*h*(T*d_q*d_k + S*d_s*d + T*S*d + T*d_v*d_out))`` and memory
        ``O(B*h*(T*S + (T + S)*d) + B*T*d_out)``. For float16, the projections, the
        attention output and the layer output are each rounded to float16.
        """
        if self.causal and source is not None:
            raise ValueError("causal attention is only defined for self-attention")
        query, key, value = self.projection(x, x if source is None else source)
        mask = combine_masks(
            causal_mask(query.shape[-2]) if self.causal else None,
            None
            if key_padding_mask is None
            else expand_key_padding_mask(key_padding_mask),
            attention_mask,
        )
        if mask is not None and mask.ndim > 2:
            mask = mask[..., np.newaxis, :, :]  # align batch axes; share across heads
        heads, weights = scaled_dot_product_attention(
            split_heads(query, self.num_heads),
            split_heads(key, self.num_heads),
            split_heads(value, self.num_heads),
            mask,
        )
        return AttentionResult(self.output_projection(merge_heads(heads)), weights)


def _validate_num_heads(num_heads: int) -> int:
    """Return ``num_heads`` as a positive ``int``."""
    heads = operator.index(num_heads)
    if heads < 1:
        raise ValueError(f"num_heads must be positive, got {heads}")
    return heads
