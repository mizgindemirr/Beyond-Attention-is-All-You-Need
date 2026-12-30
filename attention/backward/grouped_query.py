r"""Backward passes of grouped-query and multi-query attention.

Query head ``i`` reads key/value head ``a(i)``. By the chain rule for shared variables, the
gradient of a shared head is the sum over the query heads that use it:

.. math::
    \frac{\partial L}{\partial K_j} = s \sum_{i : a(i) = j}
        \frac{\partial L}{\partial Z_i}^\top Q_i, \qquad
    \frac{\partial L}{\partial V_j} = \sum_{i : a(i) = j} P_i^\top G_i .

The sum over ``i`` has the same form as the sum over the query positions inside each
product. Both are evaluated by one product in which the ``r`` query heads of a group form
one sequence of length ``r*T``. Keys and values, or their gradients, are not replicated.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention._heads import merge_heads
from attention._numerics import FloatArray
from attention.backward._contraction import round_gradient
from attention.backward._layers import (
    LayerContext,
    LayerGradients,
    Recorder,
    layer_gradients,
    optional_array,
    output_backward,
)
from attention.backward.projections import ParameterGradients
from attention.backward.scaled_dot_product import (
    AttentionGradients,
    attention_backward,
    scaled_dot_product_attention_forward,
)
from attention.functional import AttentionResult
from attention.grouped_query import GroupedQueryAttention, merge_groups
from attention.multi_query import MultiQueryAttention


def grouped_query_attention_forward(
    layer: GroupedQueryAttention,
    x: ArrayLike,
    source: ArrayLike | None = None,
    *,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
) -> tuple[AttentionResult, LayerContext]:
    """Evaluate ``layer(x, source, ...)`` and return the result with its context.

    Keys and values are kept once per key/value head.
    """
    return _forward(layer, x, source, key_padding_mask, attention_mask)


def multi_query_attention_forward(
    layer: MultiQueryAttention,
    x: ArrayLike,
    source: ArrayLike | None = None,
    *,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
) -> tuple[AttentionResult, LayerContext]:
    """Evaluate ``layer(x, source, ...)`` and return the result with its context."""
    return _forward(layer, x, source, key_padding_mask, attention_mask)


def grouped_query_attention_backward(
    context: LayerContext, grad_output: ArrayLike
) -> LayerGradients:
    """Return all gradients for ``grad_output`` of shape ``(..., T, d_out)``.

    In ``attention``, ``query``, ``scores`` and ``weights`` have ``h`` heads in
    query-head order; ``key`` and ``value`` have ``g`` heads and contain the accumulated
    contributions of all query heads of the group.
    """
    heads = merge_groups(context.heads)  # (..., g, r, T, d_v) -> (..., h, T, d_v)
    grad_heads, output = output_backward(context, heads, grad_output)
    grouped = attention_backward(
        context.attention, grad_heads.reshape(context.heads.shape)
    )
    attention = AttentionGradients(
        query=merge_groups(grouped.query),
        key=grouped.key[..., 0, :, :],  # (..., g, 1, S, d_k) -> (..., g, S, d_k)
        value=grouped.value[..., 0, :, :],
        scores=merge_groups(grouped.scores),
        weights=merge_groups(grouped.weights),
    )
    return _finish(context, attention, grad_heads, output)


def multi_query_attention_backward(
    context: LayerContext, grad_output: ArrayLike
) -> LayerGradients:
    """Return all gradients for ``grad_output`` of shape ``(..., T, d_out)``.

    As for grouped-query attention with a single key/value head: ``key`` and ``value`` in
    ``attention`` have the shape ``(..., 1, S, d)`` and sum over all query heads.
    """
    grad_heads, output = output_backward(context, context.heads, grad_output)
    attention = attention_backward(context.attention, grad_heads)
    return _finish(context, attention, grad_heads, output)


def key_value_contributions(
    context: LayerContext, gradients: LayerGradients
) -> tuple[FloatArray, FloatArray]:
    """Split the key/value gradients into the contributions of the individual query heads.

    Returns arrays ``(..., h, S, d_k)`` and ``(..., h, S, d_v)``. Summed over the query
    heads of a group they give ``gradients.attention.key`` and ``.value``. This is a tool
    for analysis: it creates the arrays of replicated size that the backward pass avoids.
    ``gradients`` must be the result of the backward pass of ``context``.
    """
    inner, attention = context.attention, gradients.attention
    work = inner.weights.dtype
    query = inner.query.reshape(attention.query.shape).astype(work, copy=False)
    weights = inner.weights.reshape(attention.weights.shape)
    scores = attention.scores.astype(work, copy=False)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        key = np.matmul(np.swapaxes(scores, -1, -2), inner.factor * query)
        value = np.matmul(
            np.swapaxes(weights, -1, -2), gradients.heads.astype(work, copy=False)
        )
    return (
        round_gradient(key, context.dtype, "keys"),
        round_gradient(value, context.dtype, "values"),
    )


def _forward(
    layer: GroupedQueryAttention | MultiQueryAttention,
    x: ArrayLike,
    source: ArrayLike | None,
    key_padding_mask: ArrayLike | None,
    attention_mask: ArrayLike | None,
) -> tuple[AttentionResult, LayerContext]:
    inputs, origin = np.asarray(x), optional_array(source)
    recorder = Recorder(scaled_dot_product_attention_forward)
    result = layer._forward(inputs, origin, key_padding_mask, attention_mask, recorder)
    context = LayerContext(
        inputs,
        origin,
        layer.query,
        layer.key,
        layer.value,
        layer.output,
        recorder.context,
        recorder.heads,
    )
    return result, context


def _finish(
    context: LayerContext,
    attention: AttentionGradients,
    grad_heads: FloatArray,
    output: ParameterGradients,
) -> LayerGradients:
    return layer_gradients(
        context,
        merge_heads(attention.query),
        merge_heads(attention.key),
        merge_heads(attention.value),
        output,
        grad_heads,
        attention,
    )
