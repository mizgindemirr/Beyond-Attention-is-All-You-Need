r"""Prefill and incremental decoding of causal attention layers with a key/value cache.

For causal self-attention the output at position ``t`` is

.. math:: y_t = \mathrm{softmax}\!\left(\frac{q_t K_{\le t}^\top}{\sqrt{d_k}}\right) V_{\le t},

and ``K_{<=t}``, ``V_{<=t}`` depend on the tokens up to ``t`` only. Evaluating the tokens in
chunks of any size, with the keys and values of earlier chunks taken from a cache, therefore
yields the same function as one evaluation of the whole sequence. The cache avoids recomputing
projections and past outputs. It does not make a decoding step independent of the context length:
the query is still compared with every cached key.

Prefill and decoding are the same operation; they differ in the state of the cache and in shape.
Prefill evaluates ``T`` queries against ``T`` keys, a decoding step one query against ``L`` keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import (
    BoolArray,
    FloatArray,
    accumulation_dtype,
    as_float_array,
    round_result,
)
from attention.blockwise import BlockPlan, BlockwiseAttention, block_weights, forward_blocks
from attention.cache import KVCache
from attention.functional import compute_scores, normalize_scores, scale_factor, weighted_sum
from attention.grouped_query import GroupedQueryAttention
from attention.multi_head import MultiHeadAttention
from attention.multi_query import MultiQueryAttention
from attention.self_attention import SelfAttention
from attention.sliding_cache import SlidingKVCache
from attention.sliding_window import SlidingWindowAttention


class CachedAttentionResult(NamedTuple):
    """Result of :meth:`CachedAttention.prefill` and :meth:`CachedAttention.decode`.

    ``output`` has shape ``(B, m, d_out)`` for ``m`` new tokens. ``weights`` is ``None`` unless
    requested. It holds the rows of the new tokens: ``(B, h, m, L)`` over the ``L`` tokens in the
    cache, new ones included, or the banded layout ``(B, h, m, w)`` of
    :func:`attention.sliding_window_attention`. Single-head attention has no axis ``h``.
    """

    output: FloatArray
    weights: FloatArray | None


@dataclass(frozen=True, eq=False)
class CachedAttention:
    """Evaluate a causal self-attention layer incrementally.

    Uses the projections of ``attention`` unchanged. The cache is a separate object that the caller
    owns and passes to every call; one layer can serve several caches.

    * Single-head, multi-head, multi-query and grouped-query layers use a :class:`KVCache` and dense
      scores ``(B, h, m, L)``.
    * :class:`BlockwiseAttention` uses a :class:`KVCache` and blocks of ``b_q x b_k`` scores.
    * :class:`SlidingWindowAttention` uses a :class:`SlidingKVCache` and scores ``(B, h, m, w)``.

    Attributes
    ----------
    attention:
        A layer with ``causal=True`` and equal query and source dimensions.
    """

    attention: (
        SelfAttention
        | MultiHeadAttention
        | MultiQueryAttention
        | GroupedQueryAttention
        | BlockwiseAttention
        | SlidingWindowAttention
    )

    def __post_init__(self) -> None:
        layer = self.layer
        if not isinstance(
            layer,
            (SelfAttention, MultiHeadAttention, MultiQueryAttention, GroupedQueryAttention),
        ):
            raise TypeError(f"{type(layer).__name__} cannot be evaluated with a cache")
        if not layer.causal:
            raise ValueError(
                "a key/value cache requires causal attention: otherwise past outputs depend on "
                "future tokens"
            )
        projections = self._projections
        if projections.query.d_in != projections.key.d_in:
            raise ValueError(
                "self-attention requires equal query and source dimensions, got "
                f"{projections.query.d_in} and {projections.key.d_in}"
            )

    @property
    def layer(
        self,
    ) -> SelfAttention | MultiHeadAttention | MultiQueryAttention | GroupedQueryAttention:
        """The layer that owns the projections, without its evaluation wrapper."""
        if isinstance(self.attention, (BlockwiseAttention, SlidingWindowAttention)):
            return self.attention.attention
        return self.attention

    @property
    def window_size(self) -> int | None:
        """Window of a sliding-window layer, otherwise ``None``."""
        if isinstance(self.attention, SlidingWindowAttention):
            return self.attention.window_size
        return None

    @property
    def _projections(self):  # an object with the attributes query, key and value
        layer = self.layer
        return layer.projection if hasattr(layer, "projection") else layer

    @property
    def _cache_shape(self) -> tuple[int, int, int]:
        """``(g, d_k, d_v)``."""
        layer, projections = self.layer, self._projections
        if isinstance(layer, GroupedQueryAttention):
            groups = layer.num_kv_heads
        else:
            groups = layer.num_heads if isinstance(layer, MultiHeadAttention) else 1
        return groups, projections.key.d_out // groups, projections.value.d_out // groups

    def new_cache(
        self,
        batch_size: int,
        *,
        capacity: int | None = None,
        growth_factor: float | None = None,
        dtype: DTypeLike | None = None,
        start_position: int = 0,
    ) -> KVCache | SlidingKVCache:
        """Create an empty cache with the head layout of the layer.

        Parameters
        ----------
        capacity, growth_factor:
            See :class:`KVCache`. ``capacity`` is required, except for a sliding window, whose
            cache always has ``window_size`` slots and accepts neither.
        dtype:
            Storage dtype. Defaults to the dtype of the layer. With another dtype every key and
            value is rounded once when it is stored, and attention still accumulates in the
            precision of the layer. Storing float32 projections as float16 halves the cache.
        start_position:
            Absolute position of the first token.
        """
        dtype = self._projections.key.weight.dtype if dtype is None else dtype
        shape = self._cache_shape
        if self.window_size is not None:
            if capacity is not None or growth_factor is not None:
                raise ValueError("the capacity of a sliding-window cache is its window size")
            return SlidingKVCache(
                batch_size,
                *shape,
                window_size=self.window_size,
                dtype=dtype,
                start_position=start_position,
            )
        if capacity is None:
            raise ValueError("capacity is required")
        return KVCache(
            batch_size,
            *shape,
            capacity=capacity,
            growth_factor=growth_factor,
            dtype=dtype,
            start_position=start_position,
        )

    def prefill(
        self,
        x: ArrayLike,
        cache: KVCache | SlidingKVCache,
        *,
        key_padding_mask: ArrayLike | None = None,
        return_weights: bool = False,
    ) -> CachedAttentionResult:
        """Process a prompt ``(B, T, d_model)`` at once and fill an *empty* cache.

        The arguments are those of :meth:`decode`. The result equals that of the layer itself.

        Notes
        -----
        Dense attention needs ``O(B*h*T^2)`` memory for the scores, blockwise attention
        ``O(B*h*(b_q*b_k + T))`` and a sliding window ``O(B*h*T*w)``.
        """
        if cache.length != 0:
            raise ValueError(
                f"prefill requires an empty cache, got {cache.length} tokens; use decode or reset"
            )
        return self._extend(x, cache, key_padding_mask, return_weights)

    def decode(
        self,
        x: ArrayLike,
        cache: KVCache | SlidingKVCache,
        *,
        key_padding_mask: ArrayLike | None = None,
        return_weights: bool = False,
    ) -> CachedAttentionResult:
        """Append ``m >= 1`` new tokens ``(B, m, d_model)`` and return their outputs.

        Only the new tokens are projected. Token ``i`` of the chunk has the absolute position
        ``cache.position + i`` and attends to all cached tokens and to the tokens of the chunk
        up to itself.

        Parameters
        ----------
        key_padding_mask:
            Boolean ``(B, m)`` array, ``True`` for real tokens. Padding is stored and excluded as a
            key from then on. As in the layers, outputs at padded positions are computed too.
        return_weights:
            Also return the weights of the new tokens.

        Raises
        ------
        ValueError, TypeError
            For inconsistent shapes, dtypes, caches and non-finite inputs, and if a fixed
            capacity is exceeded.
        FloatingPointError
            If a projection, score or output overflows, or if a key or value does not fit into the
            dtype of the cache.

        In all these cases the cache keeps the tokens it had before the call.

        Notes
        -----
        A step with ``m = 1`` takes ``O(B*(d_model^2 + h*L*(d_k + d_v)))`` time: linear in the
        context length ``L``, not constant.
        """
        return self._extend(x, cache, key_padding_mask, return_weights)

    def _extend(
        self,
        x: ArrayLike,
        cache: KVCache | SlidingKVCache,
        key_padding_mask: ArrayLike | None,
        return_weights: bool,
    ) -> CachedAttentionResult:
        inputs = as_float_array(x, "x")
        self._validate(inputs, cache)
        batch, tokens, _ = inputs.shape
        groups, d_k, d_v = self._cache_shape
        query, key, value = self._project(inputs, cache)
        # Query heads that share a key/value head form the axis r: (B, g, r, m, d_k).
        per_group = self._projections.query.d_out // (groups * d_k)
        queries = query.reshape(batch, groups, per_group, tokens, d_k)
        tail = (
            round_result(key.reshape(batch, groups, tokens, d_k), cache.dtype, "cached key"),
            round_result(value.reshape(batch, groups, tokens, d_v), cache.dtype, "cached value"),
            key_padding_mask,
        )
        if isinstance(cache, SlidingKVCache):
            attend = self._attend_one if tokens == 1 else self._attend_chunk
        elif isinstance(self.attention, BlockwiseAttention):
            attend = self._attend_blockwise
        else:
            attend = self._attend_dense
        undo = cache.snapshot(tokens)
        try:
            heads, weights = attend(queries, cache, tail, return_weights)
            heads = round_result(heads, inputs.dtype, "attention output")
            output = self.layer._merge(heads.reshape(*query.shape[:-1], d_v))
            if weights is not None:
                weights = round_result(weights, inputs.dtype, "attention weights")
                heads_axis = () if isinstance(self.layer, SelfAttention) else (-1,)
                weights = weights.reshape(batch, *heads_axis, tokens, weights.shape[-1])
        except BaseException:
            undo()
            raise
        return CachedAttentionResult(output, weights)

    def _project(
        self, x: FloatArray, cache: KVCache | SlidingKVCache
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Project the new tokens. A subclass may encode ``cache.position`` in queries and keys."""
        return self.layer._project(x, None)

    def _validate(self, x: FloatArray, cache: KVCache | SlidingKVCache) -> None:
        expected = KVCache if self.window_size is None else SlidingKVCache
        if not isinstance(cache, expected):
            raise TypeError(f"expected a {expected.__name__}, got {type(cache).__name__}")
        if x.ndim != 3 or x.shape[0] != cache.batch_size or x.shape[1] == 0:
            raise ValueError(
                f"x must have shape ({cache.batch_size}, tokens >= 1, d_model), got {x.shape}"
            )
        shape = (cache.num_kv_heads, cache.d_k, cache.d_v)
        if shape != self._cache_shape:
            raise ValueError(
                f"the cache has (num_kv_heads, d_k, d_v) = {shape}, the layer {self._cache_shape}"
            )
        if self.window_size is not None and cache.window_size != self.window_size:
            raise ValueError(
                f"the cache has window_size={cache.window_size}, the layer {self.window_size}"
            )

    # The methods below append the new tokens and return the unrounded heads (B, g, r, m, d_v) and,
    # if requested, the unrounded weights (B, g, r, m, keys).

    def _attend_dense(self, queries, cache, tail, return_weights):
        cache.append(*tail)
        shape = (*queries.shape[:4], cache.length)
        excluded = None
        if shape[3] > 1:
            positions = cache.positions
            excluded = positions > positions[-shape[3] :, np.newaxis]
        padding = _excluded_padding(cache.valid)
        if padding is not None:
            padding = padding[:, np.newaxis, np.newaxis, np.newaxis, :]
            excluded = padding if excluded is None else excluded | padding
        return _shared_kv_attention(
            queries, cache.keys, cache.values, excluded, return_weights
        )

    def _attend_blockwise(self, queries, cache, tail, return_weights):
        cache.append(*tail)
        padding = None if cache.valid.all() else cache.valid[:, np.newaxis, np.newaxis, :]
        plan = BlockPlan(
            queries,
            cache.keys[:, :, np.newaxis],
            cache.values[:, :, np.newaxis],
            scale_factor(None, cache.d_k),
            causal=True,
            padding=padding,
            pairs=None,
            query_block_size=self.attention.query_block_size,
            key_block_size=self.attention.key_block_size,
            offset=cache.length - queries.shape[3],
        )
        heads, state = forward_blocks(plan)
        return heads, block_weights(plan, state) if return_weights else None

    def _attend_one(self, queries, cache, tail, return_weights):
        """A single query sees the whole ring buffer. The order of the keys is irrelevant."""
        cache.append(*tail)
        keys, values, valid = cache.physical()
        padding = _excluded_padding(valid)
        if padding is not None:
            padding = padding[:, np.newaxis, np.newaxis, np.newaxis, :]
        heads, weights = _shared_kv_attention(queries, keys, values, padding, return_weights)
        if weights is None:
            return heads, None
        band = np.zeros((*weights.shape[:-1], cache.window_size), weights.dtype)
        band[..., cache.slot_positions - cache.position + cache.window_size] = weights
        return heads, band

    def _attend_chunk(self, queries, cache, tail, return_weights):
        """Every query attends to its own window over the cached and the new tokens."""
        window, tokens = cache.window_size, queries.shape[3]
        work = accumulation_dtype(queries.dtype)
        new_keys, new_values, mask = tail
        stored = min(window - 1, cache.length)
        old_keys, old_values, old_valid = cache.chronological(stored)
        first, last = window - 1 - stored, window - 1
        keys, values = (
            np.zeros((*new.shape[:2], last + tokens, new.shape[3]), work)
            for new in (new_keys, new_values)
        )
        valid = np.zeros((cache.batch_size, last + tokens), np.bool_)
        for target, old, new in ((keys, old_keys, new_keys), (values, old_values, new_values)):
            target[:, :, first:last] = old
            target[:, :, last:] = new
        valid[:, first:last] = old_valid
        valid[:, last:] = True if mask is None else mask
        cache.append(*tail)  # overwrites the old tokens, which have been copied

        excluded = ~sliding_window_view(valid, window, axis=-1)  # (B, m, w)
        # (B, g, 1, m, w, d): the windows overlap and are not copied
        keys, values = (
            np.swapaxes(sliding_window_view(a, window, axis=2), -1, -2)[:, :, np.newaxis]
            for a in (keys, values)
        )
        single = queries.astype(work, copy=False)[..., np.newaxis, :]
        weights = compute_scores(single, keys, scale_factor(None, cache.d_k))
        normalize_scores(weights, excluded[:, np.newaxis, np.newaxis, :, np.newaxis, :])
        heads = weighted_sum(weights, values)[..., 0, :]
        return heads, weights[..., 0, :] if return_weights else None


def _shared_kv_attention(
    queries: FloatArray,
    keys: FloatArray,
    values: FloatArray,
    excluded: BoolArray | None,
    return_weights: bool,
) -> tuple[FloatArray, FloatArray | None]:
    """Attend from ``(B, g, r, m, d_k)`` to ``(B, g, L, d)`` in the accumulation dtype.

    The ``r`` query heads of a group are evaluated as ``r*m`` queries of one matrix product, so
    shared keys and values are neither replicated nor read once per query head.
    """
    work = accumulation_dtype(queries.dtype)
    batch, groups, per_group, tokens, d_k = queries.shape
    folded = queries.reshape(batch, groups, per_group * tokens, d_k).astype(work, copy=False)
    weights = compute_scores(folded, keys.astype(work, copy=False), scale_factor(None, d_k))
    unfolded = weights.reshape(batch, groups, per_group, tokens, keys.shape[2])  # a view
    normalize_scores(unfolded, excluded)
    heads = weighted_sum(weights, values.astype(work, copy=False))
    heads = heads.reshape(batch, groups, per_group, tokens, values.shape[3])
    return heads, unfolded if return_weights else None


def _excluded_padding(valid: BoolArray) -> BoolArray | None:
    return None if valid.all() else ~valid
