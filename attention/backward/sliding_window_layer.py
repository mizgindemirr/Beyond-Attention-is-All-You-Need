"""Backward pass of the multi-head sliding-window layer."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention._heads import merge_heads
from attention.backward._layers import (
    LayerContext,
    LayerGradients,
    Recorder,
    layer_gradients,
    output_backward,
)
from attention.backward.scaled_dot_product import attention_backward
from attention.backward.sliding_window import (
    SlidingWindowContext,
    sliding_window_attention_dense_forward,
    sliding_window_attention_forward,
    sliding_window_backward,
)
from attention.functional import AttentionResult
from attention.sliding_window import SlidingWindowAttention


def sliding_window_layer_forward(
    layer: SlidingWindowAttention,
    x: ArrayLike,
    *,
    key_padding_mask: ArrayLike | None = None,
) -> tuple[AttentionResult, LayerContext]:
    """Evaluate ``layer(x, ...)`` and return the result with its context.

    ``layer.local`` selects the local or the dense implementation for both passes.
    """
    inputs = np.asarray(x)
    recorder = Recorder(
        sliding_window_attention_forward
        if layer.local
        else sliding_window_attention_dense_forward
    )
    result = layer._forward(inputs, key_padding_mask, recorder)
    p = layer.attention.projection
    context = LayerContext(
        inputs,
        None,
        p.query,
        p.key,
        p.value,
        layer.attention.output_projection,
        recorder.context,
        recorder.heads,
    )
    return result, context


def sliding_window_layer_backward(
    context: LayerContext, grad_output: ArrayLike
) -> LayerGradients:
    """Return all gradients for ``grad_output`` of shape ``(..., T, d_out)``.

    ``scores`` and ``weights`` in ``attention`` have the layout of the weights returned by
    the forward pass: ``(..., h, T, W)`` for the local, ``(..., h, T, T)`` for the dense
    implementation.
    """
    grad_heads, output = output_backward(context, context.heads, grad_output)
    if isinstance(context.attention, SlidingWindowContext):
        attention = sliding_window_backward(context.attention, grad_heads)
    else:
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
