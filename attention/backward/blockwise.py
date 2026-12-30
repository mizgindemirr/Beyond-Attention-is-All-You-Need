r"""Backward pass of blockwise attention by recomputation.

The forward pass keeps ``Q``, ``K``, ``V``, the output ``Y`` and two numbers per query: the
maximum ``c_t`` and the sum ``s_t`` of its softmax. Any block of weights follows from them,

.. math:: P_{ts} = e^{Z_{ts} - c_t} / s_t, \qquad Z_{ts} = s \, Q_t \cdot K_s ,

without its neighbours. The softmax derivative needs the row mean of ``dL/dP = G V^T``, which
seems to require a complete row. It does not, because

.. math:: \sum_s P_{ts} (G V^\top)_{ts} = \Big(\sum_s P_{ts} V_s\Big) \cdot G_t = Y_t \cdot G_t
          \quad\Rightarrow\quad
          \frac{\partial L}{\partial Z_{ts}} = P_{ts} \, (V_s \cdot G_t - Y_t \cdot G_t) .

Each block therefore yields its contribution to all gradients in a single visit. The gradient of
``Q_t`` is summed over key blocks, those of ``K_s`` and ``V_s`` over query blocks.

The derivation and the behaviour for saturated weights are in
``docs/memory_efficient_backward.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from attention._heads import merge_heads
from attention._numerics import FloatArray, round_result
from attention.backward._contraction import as_upstream_gradient, contract
from attention.backward._layers import (
    LayerContext,
    LayerGradients,
    layer_gradients,
    optional_array,
    output_backward,
)
from attention.backward.scaled_dot_product import (
    AttentionGradients,
    round_gradients,
    scaled_contract,
)
from attention.blockwise import (
    DEFAULT_BLOCK_SIZE,
    BlockPlan,
    BlockwiseAttention,
    BlockwiseResult,
    block_probabilities,
    forward_blocks,
    plan_blocks,
)
from attention.cross_attention import CrossAttention
from attention.grouped_query import merge_groups
from attention.multi_head import MultiHeadAttention
from attention.online_softmax import SoftmaxState
from attention.self_attention import SelfAttention


@dataclass(frozen=True, eq=False)
class BlockwiseContext:
    """Values of a blockwise forward pass that its backward pass needs.

    Attributes
    ----------
    plan:
        Operands, masks and block sizes. Arrays are referenced, not copied, and must not be
        modified before the backward pass.
    output:
        Attention output in the accumulation dtype. For float32 and float64 it is the array
        returned by the forward pass; for float16 it is a separate float32 array, since the
        rounded output would limit the accuracy of the gradients.
    state:
        Maximum and sum of the softmax of every query, two arrays ``(..., T)``.
    """

    plan: BlockPlan
    output: FloatArray
    state: SoftmaxState

    @property
    def query(self) -> FloatArray:
        """The queries."""
        return self.plan.query

    @property
    def key(self) -> FloatArray:
        """The keys."""
        return self.plan.key

    @property
    def value(self) -> FloatArray:
        """The values."""
        return self.plan.value

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the operands and of the gradients."""
        return self.plan.dtype

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Shape ``(..., T, d_v)`` of the attention output."""
        return self.output.shape

    @property
    def nbytes(self) -> int:
        """Bytes kept alive by the context, whether or not they are shared.

        Masks are excluded; see :attr:`mask_nbytes`.
        """
        arrays = (self.query, self.key, self.value, self.output)
        return sum(array.nbytes for array in arrays) + self.state.nbytes

    @property
    def mask_nbytes(self) -> int:
        """Bytes of the masks supplied by the caller. A causal mask takes none."""
        return self.plan.mask_nbytes


def blockwise_attention_forward(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    *,
    causal: bool = False,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
    scale: float | None = None,
    query_block_size: int = DEFAULT_BLOCK_SIZE,
    key_block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[BlockwiseResult, BlockwiseContext]:
    """Evaluate :func:`attention.blockwise_attention` and keep its context.

    The result is identical to that of the function without context. No weights are computed
    or stored.
    """
    plan = plan_blocks(
        query,
        key,
        value,
        causal,
        key_padding_mask,
        attention_mask,
        scale,
        query_block_size,
        key_block_size,
    )
    context = _run(plan)
    return BlockwiseResult(_rounded_output(context), None), context


def blockwise_attention_backward(
    context: BlockwiseContext,
    grad_output: ArrayLike,
    *,
    return_score_gradients: bool = False,
) -> AttentionGradients:
    """Return the gradients for the upstream gradient ``dL/dY``.

    Parameters
    ----------
    context:
        Second result of :func:`blockwise_attention_forward`.
    grad_output:
        Finite array with the shape and dtype of the attention output.
    return_score_gradients:
        Analysis mode: also assemble the dense gradients of the scores and weights, two arrays
        ``(..., T, S)``. Otherwise these fields are ``None``. Pairs in blocks that the mask
        removes entirely are skipped, so ``weights`` is zero there, unlike in the dense
        backward pass; ``scores`` agrees everywhere.

    Returns
    -------
    :class:`AttentionGradients` in the dtype of the operands. An operand that was broadcast in
    the forward pass receives the sum over the broadcast axes.

    Notes
    -----
    Five matrix products of ``O(B*T*S*d)``: the four of the dense backward pass and the
    recomputed scores. Memory in addition to the gradients: ``O(B * (b_q*b_k + (b_q + b_k)*d))``.
    """
    gradient = as_upstream_gradient(grad_output, context.output_shape, context.dtype)
    return round_gradients(
        backward_blocks(context, gradient, return_score_gradients), context.dtype
    )


def backward_blocks(
    context: BlockwiseContext, gradient: FloatArray, dense: bool
) -> AttentionGradients:
    """Unrounded backward pass; ``gradient`` has the accumulation dtype."""
    plan, work = context.plan, context.plan.work_dtype
    grad_query, grad_key, grad_value = (
        np.zeros(a.shape, work) for a in (plan.query, plan.key, plan.value)
    )
    pairs = (*plan.batch, plan.query.shape[-2], plan.key.shape[-2])
    grad_scores, grad_weights = (np.zeros(pairs, work) if dense else None for _ in range(2))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for rows in plan.query_blocks():
            q, g = plan.block(plan.query, rows), gradient[..., rows, :]
            row_mean = np.sum(context.output[..., rows, :] * g, axis=-1, keepdims=True)
            row_mean = _sum_to(row_mean, (*plan.batch, *row_mean.shape[-2:]))
            for columns, excluded in plan.key_blocks(rows):
                k, v = plan.block(plan.key, columns), plan.block(plan.value, columns)
                p = block_probabilities(plan, context.state, rows, columns, excluded)
                grad_value[..., columns, :] += contract(p, g, v.shape)
                block = contract(_transpose(g), _transpose(v), p.shape)  # dL/dP
                if grad_weights is not None:
                    grad_weights[..., rows, columns] = block
                block -= row_mean
                block *= p  # dL/dZ
                del p
                if grad_scores is not None:
                    grad_scores[..., rows, columns] = block
                grad_query[..., rows, :] += scaled_contract(
                    _transpose(block), k, q.shape, plan.factor
                )
                grad_key[..., columns, :] += scaled_contract(block, q, k.shape, plan.factor)
                del block
    return AttentionGradients(grad_query, grad_key, grad_value, grad_scores, grad_weights)


def blockwise_layer_forward(
    layer: BlockwiseAttention,
    x: ArrayLike,
    source: ArrayLike | None = None,
    *,
    key_padding_mask: ArrayLike | None = None,
    attention_mask: ArrayLike | None = None,
) -> tuple[BlockwiseResult, LayerContext]:
    """Evaluate ``layer(x, source, ...)`` and return the result with its context.

    Works for every attention layer that :class:`~attention.BlockwiseAttention` accepts.
    """
    inputs, origin = np.asarray(x), optional_array(source)
    attention = _run(layer.plan(inputs, origin, key_padding_mask, attention_mask))
    heads = _rounded_output(attention)
    inner = layer.attention
    if isinstance(inner, (SelfAttention, CrossAttention)):
        p, output = inner.projection, None
    elif isinstance(inner, MultiHeadAttention):
        p, output = inner.projection, inner.output_projection
    else:
        p, output = inner, inner.output
    context = LayerContext(
        inputs, origin, p.query, p.key, p.value, output, attention, heads
    )
    return BlockwiseResult(inner._merge(heads), None), context


def blockwise_layer_backward(
    context: LayerContext,
    grad_output: ArrayLike,
    *,
    return_score_gradients: bool = False,
) -> LayerGradients:
    """Return all gradients for an upstream gradient with the shape of the layer output.

    The result has the layout that the dense backward pass of the same layer returns. The fields
    ``scores`` and ``weights`` of ``attention`` are ``None`` unless requested.
    """
    if not isinstance(context.attention, BlockwiseContext):
        raise TypeError("the context does not belong to a blockwise forward pass")
    # Head axes of the projected operands: (..., g, r, T, d), (..., h, T, d) or (..., T, d).
    head_axes = context.attention.query.ndim - context.x.ndim
    if context.output is None:
        grad_heads = as_upstream_gradient(grad_output, context.heads.shape, context.dtype)
        output = None
    else:
        heads = merge_groups(context.heads) if head_axes == 2 else context.heads
        grad_heads, output = output_backward(context, heads, grad_output)
    attention = backward_blocks(
        context.attention,
        grad_heads.reshape(context.heads.shape),
        return_score_gradients,
    )
    if head_axes == 2:
        attention = AttentionGradients(
            query=merge_groups(attention.query),
            key=attention.key[..., 0, :, :],  # (..., g, 1, S, d) -> (..., g, S, d)
            value=attention.value[..., 0, :, :],
            scores=None if attention.scores is None else merge_groups(attention.scores),
            weights=None if attention.weights is None else merge_groups(attention.weights),
        )
    sequences = (attention.query, attention.key, attention.value)
    if head_axes:
        sequences = tuple(merge_heads(a) for a in sequences)
    return layer_gradients(context, *sequences, output, grad_heads, attention)


def _run(plan: BlockPlan) -> BlockwiseContext:
    return BlockwiseContext(plan, *forward_blocks(plan))


def _rounded_output(context: BlockwiseContext) -> FloatArray:
    return round_result(context.output, context.dtype, "attention output")


def _sum_to(x: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Sum the axes of ``x`` along which ``shape`` was broadcast."""
    extra = x.ndim - len(shape)
    axes = [i for i in range(x.ndim) if i < extra or x.shape[i] != shape[i - extra]]
    return x.sum(axis=tuple(axes), keepdims=True).reshape(shape) if axes else x


def _transpose(x: FloatArray) -> FloatArray:
    return np.swapaxes(x, -1, -2)
