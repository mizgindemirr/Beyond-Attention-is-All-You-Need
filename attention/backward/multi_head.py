r"""Backward pass of multi-head attention.

Splitting heads is a reshape followed by a transpose, so its adjoint is the inverse
permutation: the gradient of the concatenated heads is split like the queries, and the
gradients of the split queries, keys and values are merged like the head outputs. No head
influences another one except through ``W_O`` and the shared inputs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention._heads import merge_heads
from attention.backward._layers import (
    LayerContext,
    LayerGradients,
    Recorder,
    layer_gradients,
    optional_array,
    output_backward,
)
from attention.backward.scaled_dot_product import (
    attention_backward,
    scaled_dot_product_attention_forward,
)
from attention.functional import AttentionResult
from attention.multi_head import MultiHeadAttention


def multi_head_attention_forward(
    layer: MultiHeadAttention,
    x: ArrayLike,
    source: ArrayLike | None = None,
    *,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
) -> tuple[AttentionResult, LayerContext]:
    """Evaluate ``layer(x, source, ...)`` and return the result with its context.

    The context keeps queries, keys, values, weights and head outputs alive, that is
    ``B*h*(T*(d_k + d_v) + S*(d_k + d_v) + T*S)`` elements.
    """
    inputs, origin = np.asarray(x), optional_array(source)
    recorder = Recorder(scaled_dot_product_attention_forward)
    result = layer._forward(inputs, origin, key_padding_mask, attention_mask, recorder)
    p = layer.projection
    context = LayerContext(
        inputs,
        origin,
        p.query,
        p.key,
        p.value,
        layer.output_projection,
        recorder.context,
        recorder.heads,
    )
    return result, context


def multi_head_attention_backward(
    context: LayerContext, grad_output: ArrayLike
) -> LayerGradients:
    """Return all gradients for ``grad_output`` of shape ``(..., T, d_out)``.

    ``attention`` in the result holds the gradients of the individual heads: ``query``
    ``(..., h, T, d_k)``, ``key`` ``(..., h, S, d_k)``, ``value`` ``(..., h, S, d_v)`` and
    ``scores`` and ``weights`` ``(..., h, T, S)``.
    """
    grad_heads, output = output_backward(context, context.heads, grad_output)
    attention = attention_backward(context.attention, grad_heads)
    return layer_gradients(
        context,
        merge_heads(attention.query),
        merge_heads(attention.key),
        merge_heads(attention.value),
        output,
        grad_heads,
        attention,
    )
