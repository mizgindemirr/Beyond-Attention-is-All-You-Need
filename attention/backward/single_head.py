"""Backward passes of the single-head self- and cross-attention layers."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention.backward._contraction import as_upstream_gradient
from attention.backward._layers import (
    LayerContext,
    LayerGradients,
    Recorder,
    layer_gradients,
)
from attention.backward.scaled_dot_product import (
    attention_backward,
    scaled_dot_product_attention_forward,
)
from attention.cross_attention import CrossAttention
from attention.functional import AttentionResult
from attention.self_attention import SelfAttention


def self_attention_forward(
    layer: SelfAttention,
    x: ArrayLike,
    *,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
) -> tuple[AttentionResult, LayerContext]:
    """Evaluate ``layer(x, ...)`` and return the result together with its context."""
    inputs = np.asarray(x)
    recorder = Recorder(scaled_dot_product_attention_forward)
    result = layer._forward(inputs, key_padding_mask, attention_mask, recorder)
    p = layer.projection
    context = LayerContext(
        inputs, None, p.query, p.key, p.value, None, recorder.context, recorder.heads
    )
    return result, context


def cross_attention_forward(
    layer: CrossAttention,
    x: ArrayLike,
    source: ArrayLike,
    *,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
) -> tuple[AttentionResult, LayerContext]:
    """Evaluate ``layer(x, source, ...)`` and return the result with its context."""
    inputs, origin = np.asarray(x), np.asarray(source)
    recorder = Recorder(scaled_dot_product_attention_forward)
    result = layer._forward(inputs, origin, key_padding_mask, attention_mask, recorder)
    p = layer.projection
    context = LayerContext(
        inputs, origin, p.query, p.key, p.value, None, recorder.context, recorder.heads
    )
    return result, context


def single_head_attention_backward(
    context: LayerContext, grad_output: ArrayLike
) -> LayerGradients:
    """Differentiate a :class:`SelfAttention` or :class:`CrossAttention` layer.

    ``grad_output`` has the shape ``(..., T, d_v)`` and dtype of the layer output. For
    self-attention the three contributions to the input gradient are added; for
    cross-attention ``input`` and ``source`` are separate.
    """
    if context.output is not None:
        raise ValueError("the context belongs to a layer with an output projection")
    gradient = as_upstream_gradient(
        grad_output, context.attention.output_shape, context.dtype
    )
    attention = attention_backward(context.attention, gradient)
    return layer_gradients(
        context,
        attention.query,
        attention.key,
        attention.value,
        None,
        gradient,
        attention,
    )
