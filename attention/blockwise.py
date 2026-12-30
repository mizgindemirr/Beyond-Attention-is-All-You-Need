r"""Blockwise scaled dot-product attention without the ``T x S`` weight matrix.

Queries are split into blocks of ``b_q`` and keys and values into blocks of ``b_k`` positions. For
one query block, let ``c`` and ``s`` be the running statistics of
:mod:`attention.online_softmax` and ``O`` the output over the keys read so far. A key block with
scores ``Z`` updates

.. math:: c' = \max(c, \max_j Z_j), \quad \alpha = e^{c - c'}, \quad
          s' = \alpha s + \sum_j e^{Z_j - c'}, \quad
          O' = \frac{\alpha s}{s'} O + \sum_j \frac{e^{Z_j - c'}}{s'} V_j .

After the last key block ``O`` equals ``softmax(Q K^T / sqrt(d_k)) V``: the function is that of
:func:`attention.scaled_dot_product_attention`, evaluated in a different order. The number of
arithmetic operations remains proportional to ``T * S``; only the memory becomes linear.

``O`` is normalised after every block, as in Algorithm 1 of FlashAttention (Dao et al., 2022). It is
then a convex combination of values at every step, so it is bounded by the largest value and
cannot overflow. FlashAttention-2 (Dao, 2023) accumulates ``s O`` instead and divides once. The
division of the block by ``s'`` takes one operation per score, as in dense attention.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import (
    BoolArray,
    FloatArray,
    accumulation_dtype,
    as_float_array,
    require_finite,
    require_same_dtype,
    round_result,
)
from attention.cross_attention import CrossAttention
from attention.functional import compute_scores, scale_factor
from attention.grouped_query import GroupedQueryAttention, merge_groups
from attention.masking import as_mask
from attention.multi_head import MultiHeadAttention
from attention.multi_query import MultiQueryAttention
from attention.online_softmax import (
    SoftmaxState,
    accumulate,
    normalize,
    online_softmax_init,
    safe_divisor,
)
from attention.self_attention import SelfAttention

# A compromise measured on one CPU, see docs/memory_scaling_analysis.md. No size is best everywhere.
DEFAULT_BLOCK_SIZE = 256


class BlockwiseResult(NamedTuple):
    """Result of blockwise attention.

    ``output`` has shape ``(..., T, d_v)``. ``weights`` is ``None`` unless requested; the matrix
    ``(..., T, S)`` is exactly the memory that the blockwise evaluation avoids.
    """

    output: FloatArray
    weights: FloatArray | None


def blockwise_attention(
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
    return_weights: bool = False,
) -> BlockwiseResult:
    """Evaluate scaled dot-product attention in blocks.

    Parameters
    ----------
    query, key, value:
        Finite arrays ``(..., T, d_k)``, ``(..., S, d_k)`` and ``(..., S, d_v)`` with equal dtype.
        Leading dimensions broadcast. They are never replicated, so shared key/value heads
        may be passed with a head axis of length one.
    causal:
        Restrict query ``t`` to keys ``s <= t``; requires ``T == S``. The mask is evaluated per
        block. Keys after the last query of a block are not read at all.
    key_padding_mask:
        Boolean array broadcastable to the shape ``(..., S)`` of the scores without their
        query axis; ``True`` marks real tokens. For inputs with a head axis its shape must be
        ``(B, 1, S)``. A key block without real tokens is skipped.
    attention_mask:
        Boolean array broadcastable to ``(..., T, S)``. A dense mask is an input and needs
        ``T * S`` bytes by itself; it is read blockwise and not copied. Causal and padding masks
        should use the arguments above, query padding the shape ``(..., T, 1)``.
    scale:
        Score multiplier; ``None`` selects ``1 / sqrt(d_k)``.
    query_block_size, key_block_size:
        Positive block sizes. They need not divide the lengths and may exceed them.
    return_weights:
        Also return the weights ``(..., T, S)``. They are computed in a second pass and take
        ``O(B * T * S)`` memory, which removes the advantage over dense attention.

    Returns
    -------
    :class:`BlockwiseResult` in the input dtype. A query without admissible keys has a zero
    output. Errors are raised as by :func:`attention.scaled_dot_product_attention`.

    Notes
    -----
    Time ``O(B*T*S*(d_k + d_v))``; about half of it for causal attention. Memory in addition to
    inputs and output: ``O(B * (b_q*b_k + b_q*(d_k + d_v) + T))``.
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
    output, state = forward_blocks(plan)
    return BlockwiseResult(
        round_result(output, plan.dtype, "attention output"),
        block_weights(plan, state) if return_weights else None,
    )


@dataclass(frozen=True, eq=False)
class BlockwiseAttention:
    """Evaluate the attention of an existing layer blockwise.

    Uses the projections, the head layout and the ``causal`` flag of ``attention`` and computes
    the same function. Unlike :class:`~attention.SlidingWindowAttention`, it does not change
    which keys a query attends to.

    Attributes
    ----------
    attention:
        Single-head, multi-head, multi-query or grouped-query layer.
    query_block_size, key_block_size:
        Block sizes, see :func:`blockwise_attention`.
    """

    attention: (
        SelfAttention
        | CrossAttention
        | MultiHeadAttention
        | MultiQueryAttention
        | GroupedQueryAttention
    )
    query_block_size: int = DEFAULT_BLOCK_SIZE
    key_block_size: int = DEFAULT_BLOCK_SIZE

    def __post_init__(self) -> None:
        for name in ("query_block_size", "key_block_size"):
            object.__setattr__(self, name, validate_block_size(getattr(self, name), name))

    def __call__(
        self,
        x: ArrayLike,
        source: ArrayLike | None = None,
        *,
        key_padding_mask: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
        return_weights: bool = False,
    ) -> BlockwiseResult:
        """Evaluate the layer.

        The arguments are those of ``attention``: ``key_padding_mask`` has shape ``(..., S)`` and
        ``attention_mask`` ``(..., T, S)``, both without a head axis. The weights are ``None``
        unless ``return_weights`` is set, and then have the layout of the layer.
        """
        plan = self.plan(x, source, key_padding_mask, attention_mask)
        output, state = forward_blocks(plan)
        heads = round_result(output, plan.dtype, "attention output")
        weights = None
        if return_weights:
            weights = block_weights(plan, state)
            if self.head_axes == 2:
                weights = merge_groups(weights)
        return BlockwiseResult(self.attention._merge(heads), weights)

    @property
    def num_parameters(self) -> int:
        """Number of weights and biases; equal to that of ``attention``."""
        layer = self.attention
        if isinstance(layer, (SelfAttention, CrossAttention)):
            return layer.projection.num_parameters
        return layer.num_parameters

    @property
    def head_axes(self) -> int:
        """Number of head axes of the projected operands: groups count separately."""
        if isinstance(self.attention, GroupedQueryAttention):
            return 2
        return 0 if isinstance(self.attention, (SelfAttention, CrossAttention)) else 1

    def plan(
        self,
        x: ArrayLike,
        source: ArrayLike | None,
        key_padding_mask: ArrayLike | None,
        attention_mask: ArrayLike | None,
    ) -> BlockPlan:
        """Project the inputs and prepare the blockwise evaluation."""
        causal = getattr(self.attention, "causal", False)
        if causal and source is not None:
            raise ValueError("causal attention is only defined for self-attention")
        query, key, value = self.attention._project(x, source)
        heads = (1,) * self.head_axes
        if key_padding_mask is not None:
            padding = as_mask(key_padding_mask, "key_padding_mask")
            if padding.ndim > 1:
                padding = padding.reshape(*padding.shape[:-1], *heads, padding.shape[-1])
            key_padding_mask = padding
        if attention_mask is not None:
            pairs = as_mask(attention_mask, "attention_mask")
            if pairs.ndim > 2:
                pairs = pairs.reshape(*pairs.shape[:-2], *heads, *pairs.shape[-2:])
            attention_mask = pairs
        return plan_blocks(
            query,
            key,
            value,
            causal,
            key_padding_mask,
            attention_mask,
            None,
            self.query_block_size,
            self.key_block_size,
        )


# The remaining definitions are shared with the backward pass and are not public.


@dataclass(frozen=True, eq=False)
class BlockPlan:
    """Validated operands, masks and block sizes of one blockwise evaluation.

    ``padding`` ``(..., S)`` and ``pairs`` ``(..., T, S)`` are views of the masks of the caller.
    ``batch`` is the batch shape of the scores; that of the output includes the values as well.
    With ``causal``, query ``t`` sees the keys ``s <= t + offset``; the offset is the number of
    cached tokens before the first query, see :mod:`attention.decoding`.
    """

    query: FloatArray
    key: FloatArray
    value: FloatArray
    factor: float
    causal: bool
    padding: BoolArray | None
    pairs: BoolArray | None
    query_block_size: int
    key_block_size: int
    offset: int = 0

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the operands."""
        return self.query.dtype

    @property
    def work_dtype(self) -> np.dtype:
        """Accumulation dtype."""
        return accumulation_dtype(self.dtype)

    @property
    def batch(self) -> tuple[int, ...]:
        """Batch shape of the scores."""
        return np.broadcast_shapes(self.query.shape[:-2], self.key.shape[:-2])

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Shape ``(..., T, d_v)`` of the output."""
        batch = np.broadcast_shapes(self.batch, self.value.shape[:-2])
        return (*batch, self.query.shape[-2], self.value.shape[-1])

    @property
    def mask_nbytes(self) -> int:
        """Bytes of the masks supplied by the caller, without broadcast repetitions."""
        return sum(
            math.prod(n for n, step in zip(mask.shape, mask.strides) if step != 0)
            for mask in (self.padding, self.pairs)
            if mask is not None
        )

    def query_blocks(self) -> Iterator[slice]:
        """Yield the ranges of the query blocks."""
        return _ranges(self.query.shape[-2], self.query_block_size)

    def key_blocks(self, rows: slice) -> Iterator[tuple[slice, BoolArray | None]]:
        """Yield ``(columns, excluded)`` for the key blocks visible to a query block.

        ``excluded`` broadcasts to the scores of the block, or is ``None`` if every pair is
        admissible. Blocks without any admissible pair are omitted. For causal attention the
        range of keys ends with the last query, whatever the block sizes are.
        """
        stop = self.key.shape[-2]
        if self.causal:
            stop = min(stop, rows.stop + self.offset)
        for columns in _ranges(stop, self.key_block_size):
            excluded = self._excluded(rows, columns)
            if excluded is None or not excluded.all():
                yield columns, excluded

    def _excluded(self, rows: slice, columns: slice) -> BoolArray | None:
        parts = []
        if self.causal and columns.stop - 1 > rows.start + self.offset:
            queries = np.arange(rows.start, rows.stop)[:, np.newaxis] + self.offset
            parts.append(np.arange(columns.start, columns.stop) > queries)
        if self.padding is not None:
            parts.append(~self.padding[..., np.newaxis, columns])
        if self.pairs is not None:
            parts.append(~self.pairs[..., rows, columns])
        excluded = None
        for part in parts:
            if part.any():
                excluded = part if excluded is None else excluded | part
        return excluded

    def scores(self, rows: slice, columns: slice, excluded: BoolArray | None) -> FloatArray:
        """Return the scores of a block with ``-inf`` at excluded pairs."""
        scores = compute_scores(
            self.block(self.query, rows), self.block(self.key, columns), self.factor
        )
        if excluded is not None:
            np.copyto(scores, -np.inf, where=excluded)
            usable = np.isfinite(scores)
            usable |= excluded
        else:
            usable = np.isfinite(scores)
        if not usable.all():
            raise FloatingPointError(
                f"attention scores overflowed the range of {scores.dtype}"
            )
        return scores

    def block(self, operand: FloatArray, positions: slice) -> FloatArray:
        """Return positions of an operand in the accumulation dtype."""
        return operand[..., positions, :].astype(self.work_dtype, copy=False)


def plan_blocks(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    causal: bool,
    key_padding_mask: ArrayLike | None,
    attention_mask: ArrayLike | None,
    scale: float | None,
    query_block_size: int,
    key_block_size: int,
) -> BlockPlan:
    """Validate all arguments of :func:`blockwise_attention`."""
    operands = {
        name: as_float_array(array, name)
        for name, array in (("query", query), ("key", key), ("value", value))
    }
    require_same_dtype(**operands)
    q, k, v = operands.values()
    if min(q.ndim, k.ndim, v.ndim) < 2:
        raise ValueError(
            "query, key and value must have shape (..., length, d), "
            f"got {q.shape}, {k.shape} and {v.shape}"
        )
    if q.shape[-1] == 0 or q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "query and key must share a non-zero last dimension d_k, "
            f"got {q.shape} and {k.shape}"
        )
    if k.shape[-2] != v.shape[-2]:
        raise ValueError(
            f"key and value must share the length S, got {k.shape} and {v.shape}"
        )
    length, source_length = q.shape[-2], k.shape[-2]
    if causal and length != source_length:
        raise ValueError(
            f"causal attention requires equal lengths, got T={length} and S={source_length}"
        )
    try:
        batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2])
        np.broadcast_shapes(batch, v.shape[:-2])
    except ValueError as error:
        raise ValueError(
            f"batch dimensions do not broadcast: {q.shape}, {k.shape} and {v.shape}"
        ) from error
    for name, array in operands.items():
        require_finite(array, name)
    return BlockPlan(
        q,
        k,
        v,
        scale_factor(scale, q.shape[-1]),
        bool(causal),
        _mask_view(key_padding_mask, "key_padding_mask", batch, (source_length,)),
        _mask_view(attention_mask, "attention_mask", batch, (length, source_length)),
        validate_block_size(query_block_size, "query_block_size"),
        validate_block_size(key_block_size, "key_block_size"),
    )


def forward_blocks(plan: BlockPlan) -> tuple[FloatArray, SoftmaxState]:
    """Return the unrounded output and the final normalisation statistics ``(..., T)``."""
    output = np.zeros(plan.output_shape, plan.work_dtype)
    state = online_softmax_init((*plan.batch, plan.query.shape[-2]), plan.dtype)
    limit = np.finfo(plan.work_dtype).max
    for rows in plan.query_blocks():
        result = output[..., rows, :]
        maximum, total = state.maximum[..., rows], state.total[..., rows]
        for columns, excluded in plan.key_blocks(rows):
            terms = plan.scores(rows, columns, excluded)
            previous = total
            maximum, total, rescale = accumulate(terms, maximum, total)
            divisor = safe_divisor(total)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                terms /= divisor[..., np.newaxis]
                result *= (rescale * previous / divisor)[..., np.newaxis]
                result += np.matmul(terms, plan.block(plan.value, columns))
            # A convex combination: an infinity can only stem from weights summing to 1 + eps.
            np.clip(result, -limit, limit, out=result)
            del terms  # otherwise it would coexist with the scores of the next block
        state.maximum[..., rows], state.total[..., rows] = maximum, total
    return output, state


def block_probabilities(
    plan: BlockPlan,
    state: SoftmaxState,
    rows: slice,
    columns: slice,
    excluded: BoolArray | None,
) -> FloatArray:
    """Recompute the attention weights of one block from the final statistics."""
    weights = plan.scores(rows, columns, excluded)
    normalize(weights, SoftmaxState(state.maximum[..., rows], state.total[..., rows]))
    return weights


def block_weights(plan: BlockPlan, state: SoftmaxState) -> FloatArray:
    """Assemble the dense weights ``(..., T, S)`` in the dtype of the operands."""
    shape = (*plan.batch, plan.query.shape[-2], plan.key.shape[-2])
    weights = np.zeros(shape, plan.dtype)
    for rows in plan.query_blocks():
        for columns, excluded in plan.key_blocks(rows):
            weights[..., rows, columns] = block_probabilities(
                plan, state, rows, columns, excluded
            )
    return weights


def validate_block_size(size: int, name: str) -> int:
    """Return ``size`` as a positive ``int``."""
    result = operator.index(size)
    if result < 1:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _ranges(length: int, size: int) -> Iterator[slice]:
    for start in range(0, length, size):
        yield slice(start, min(start + size, length))


def _mask_view(
    mask: ArrayLike | None, name: str, batch: tuple[int, ...], positions: tuple[int, ...]
) -> BoolArray | None:
    """Validate a mask and broadcast its position axes, but not its batch axes."""
    if mask is None:
        return None
    array = as_mask(mask, name)
    try:
        np.broadcast_to(array, (*batch, *positions))
        return np.broadcast_to(array, (*array.shape[: -len(positions)], *positions))
    except ValueError as error:
        raise ValueError(
            f"{name} of shape {array.shape} is not broadcastable to {(*batch, *positions)}"
        ) from error
