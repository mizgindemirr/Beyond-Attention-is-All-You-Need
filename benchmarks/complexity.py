"""Closed-form parameter, memory and operation counts.

Everything in this module is theoretical; nothing is measured. Conventions:

* A product of ``(m, n)`` and ``(n, p)`` matrices costs ``2*m*n*p`` floating-point
  operations (one multiplication and one addition per term).
* Softmax is counted as five operations per score: maximum, subtraction, exponential,
  sum and division. An exponential is counted once although it costs far more time.
* Validation, masking and data movement are not counted.
* float16 scores are held in float32, the accumulation dtype of the package.
"""

from __future__ import annotations

from dataclasses import dataclass

ITEM_BYTES = {"float16": 2, "float32": 4, "float64": 8}
ACCUMULATION_BYTES = {"float16": 4, "float32": 4, "float64": 8}
SOFTMAX_OPERATIONS = 5


@dataclass(frozen=True)
class LayerCost:
    """Theoretical cost of one forward pass of a shared-KV attention layer.

    ``peak_bytes`` is the size of the tensors that must coexist when the head outputs are
    computed: queries, keys, values, scores and head outputs, plus the float32 copy
    of the values for float16. It is a lower bound for this implementation, not a
    prediction of the measured peak.
    """

    parameters: int
    parameter_bytes: int
    kv_bytes: int
    score_bytes: int
    peak_bytes: int
    projection_flops: int
    attention_flops: int
    softmax_flops: int

    @property
    def flops(self) -> int:
        """Total number of counted operations."""
        return self.projection_flops + self.attention_flops + self.softmax_flops


def layer_cost(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    length: int,
    batch: int = 1,
    dtype: str = "float32",
    band: int | None = None,
) -> LayerCost:
    """Return the cost of self-attention without biases and ``d_k = d_v = d_model / h``.

    ``num_kv_heads`` is ``h`` for multi-head and one for multi-query attention. ``band``
    is the number of keys scored per query; it defaults to ``length`` (full attention) and
    is the band width for local sliding-window attention.
    """
    if d_model % num_heads or num_heads % num_kv_heads:
        raise ValueError(
            f"invalid layout: d_model={d_model}, num_heads={num_heads}, "
            f"num_kv_heads={num_kv_heads}"
        )
    keys = length if band is None else band
    d_head = d_model // num_heads
    kv_width = num_kv_heads * d_head
    item, work = ITEM_BYTES[dtype], ACCUMULATION_BYTES[dtype]

    parameters = 2 * d_model * d_model + 2 * d_model * kv_width
    tokens = batch * length
    kv_elements = 2 * tokens * kv_width
    scores = num_heads * tokens * keys
    qkv_elements = tokens * d_model + kv_elements
    widened_values = kv_elements // 2 * work if work != item else 0
    return LayerCost(
        parameters=parameters,
        parameter_bytes=parameters * item,
        kv_bytes=kv_elements * item,
        score_bytes=scores * work,
        peak_bytes=qkv_elements * item
        + widened_values
        + (scores + tokens * d_model) * work,
        projection_flops=2 * tokens * parameters,
        attention_flops=2 * 2 * scores * d_head,
        softmax_flops=SOFTMAX_OPERATIONS * scores,
    )


@dataclass(frozen=True)
class BackwardCost:
    """Theoretical cost of one backward pass of a shared-KV attention layer.

    ``context_bytes`` is the size of the values kept from the forward pass: queries, keys,
    values, head outputs and unrounded weights. Inputs and parameters are not included.
    """

    context_bytes: int
    projection_flops: int
    attention_flops: int
    softmax_flops: int

    @property
    def flops(self) -> int:
        """Total number of counted operations."""
        return self.projection_flops + self.attention_flops + self.softmax_flops


def backward_cost(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    length: int,
    batch: int = 1,
    dtype: str = "float32",
    band: int | None = None,
) -> BackwardCost:
    """Return the cost of differentiating the layer described by :func:`layer_cost`.

    Every matrix product of the forward pass has two operands and therefore two products of
    the same cost in the backward pass, so projections and attention cost twice as much as
    forward. The softmax derivative takes five operations per score: shift, product,
    sum, subtraction and product.
    """
    forward = layer_cost(d_model, num_heads, num_kv_heads, length, batch, dtype, band)
    heads = batch * length * d_model  # the queries and the head outputs have this size
    return BackwardCost(
        context_bytes=2 * heads * ITEM_BYTES[dtype]
        + forward.kv_bytes
        + forward.score_bytes,
        projection_flops=2 * forward.projection_flops,
        attention_flops=2 * forward.attention_flops,
        softmax_flops=forward.softmax_flops,
    )


@dataclass(frozen=True)
class DecodingCost:
    """Theoretical cost of one decoding step of :class:`attention.CachedAttention`."""

    cache_bytes: int
    cache_bytes_read: int
    flops: int


def decoding_cost(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    position: int,
    batch: int = 1,
    dtype: str = "float32",
) -> DecodingCost:
    """Return the cost of one decoding step attending to ``position`` cached tokens.

    Each step projects one token and scores it against ``position`` keys for every query
    head. All cached keys and values are read once per step.
    """
    if d_model % num_heads or num_heads % num_kv_heads:
        raise ValueError("invalid head layout")
    d_head = d_model // num_heads
    kv_width = num_kv_heads * d_head
    cache = 2 * batch * position * kv_width * ITEM_BYTES[dtype]
    parameters = 2 * d_model * d_model + 2 * d_model * kv_width
    scores = batch * num_heads * position
    return DecodingCost(
        cache_bytes=cache,
        cache_bytes_read=cache,
        flops=2 * batch * parameters + (4 * d_head + SOFTMAX_OPERATIONS) * scores,
    )


def uncached_step_flops(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    position: int,
    batch: int = 1,
    *,
    last_query_only: bool = False,
) -> int:
    """Return the operations for the newest of ``position`` tokens without a cache.

    By default the whole layer is evaluated on the prefix and all outputs except the last one are
    discarded. With ``last_query_only`` just one query is evaluated, but the keys and values of the
    whole prefix are still projected again.
    """
    if not last_query_only:
        return layer_cost(d_model, num_heads, num_kv_heads, position, batch).flops
    kv_width = num_kv_heads * (d_model // num_heads)
    repeated = 2 * batch * (position - 1) * 2 * d_model * kv_width
    return decoding_cost(d_model, num_heads, num_kv_heads, position, batch).flops + repeated


def kv_cache_bytes(
    length: int,
    num_kv_heads: int,
    d_k: int,
    d_v: int,
    *,
    batch: int = 1,
    dtype: str = "float32",
    layers: int = 1,
) -> int:
    """Return ``layers * B * length * g * (d_k + d_v) * bytes``.

    ``length`` is the number of stored tokens for the logical size and the capacity for the
    allocated size. A sliding window stores ``min(length, w)`` tokens and allocates ``w``.
    """
    return layers * batch * length * num_kv_heads * (d_k + d_v) * ITEM_BYTES[dtype]


def window_pairs(length: int, left: int, right: int) -> int:
    """Return the number of query-key pairs with ``-left <= s - t <= right``."""

    def missing(reach: int) -> int:  # pairs cut off by one sequence boundary
        cut = min(reach, length)
        return cut * reach - cut * (cut - 1) // 2

    return length * (left + 1 + right) - missing(left) - missing(right)


@dataclass(frozen=True)
class AttentionCost:
    """Theoretical memory and operations of one attention *function*, without projections.

    All sizes are in bytes and follow the allocations of this package for float32 and float64.
    ``K`` and ``V`` are counted once per key/value head.

    Attributes
    ----------
    input_bytes:
        Queries, keys and values.
    output_bytes:
        Attention output.
    score_bytes:
        Largest array of scores: ``B*h*T*S`` elements dense, ``B*h*b_q*b_k`` blockwise.
    probability_bytes:
        Largest array of weights. It is the buffer of the scores, since softmax works in place,
        and is therefore not added to the totals again.
    forward_auxiliary_bytes:
        Memory that coexists with inputs and output at the peak of the forward pass: scores, a
        boolean array for the overflow check and, blockwise, the normalisation statistics.
    saved_bytes:
        Values kept for the backward pass, inputs included.
    gradient_bytes:
        Gradients of queries, keys and values.
    backward_auxiliary_bytes:
        Memory that coexists with the saved values and the gradients at the peak of the backward
        pass. The dense pass includes the gradients of scores and weights, which it returns.
    forward_operations, backward_operations:
        Counted operations. Recomputed scores belong to the backward pass.
    """

    input_bytes: int
    output_bytes: int
    score_bytes: int
    probability_bytes: int
    forward_auxiliary_bytes: int
    saved_bytes: int
    gradient_bytes: int
    backward_auxiliary_bytes: int
    forward_operations: int
    backward_operations: int

    @property
    def forward_peak_bytes(self) -> int:
        """Memory allocated by the forward pass at its peak."""
        return self.output_bytes + self.forward_auxiliary_bytes

    @property
    def backward_peak_bytes(self) -> int:
        """Memory allocated by the backward pass at its peak, without saved values."""
        return self.gradient_bytes + self.backward_auxiliary_bytes

    @property
    def total_peak_bytes(self) -> int:
        """Peak over both passes with inputs, output and upstream gradient."""
        saved = self.input_bytes + max(
            self.saved_bytes - self.input_bytes, self.output_bytes
        )
        backward = saved + self.output_bytes + self.backward_peak_bytes
        return max(self.input_bytes + self.forward_peak_bytes, backward)


def attention_cost(
    length: int,
    source_length: int,
    d_k: int,
    d_v: int,
    *,
    num_heads: int = 1,
    num_kv_heads: int | None = None,
    batch: int = 1,
    dtype: str = "float32",
    blocks: tuple[int, int] | None = None,
    causal: bool = False,
) -> AttentionCost:
    """Return the cost of dense (``blocks=None``) or blockwise attention.

    ``blocks`` is ``(b_q, b_k)``. ``causal`` only changes blockwise attention, which skips the
    keys after the last query of a block; dense attention scores all pairs and needs a mask,
    which is an input and not included.
    """
    if dtype not in ("float32", "float64"):
        raise ValueError(f"the model covers float32 and float64, got {dtype}")
    if causal and length != source_length:
        raise ValueError("causal attention requires equal lengths")
    kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    shared = kv_heads != num_heads
    item = ITEM_BYTES[dtype]
    rows, kv_rows = batch * num_heads, batch * kv_heads
    queries, keys = rows * length * d_k, kv_rows * source_length * d_k
    values, outputs = kv_rows * source_length * d_v, rows * length * d_v
    inputs = (queries + keys + values) * item
    both = d_k + d_v
    if blocks is None:
        pairs = rows * length * source_length
        # Shared heads: a contraction rearranges one array of scores while two are alive.
        contracted = 3 * pairs * item if shared else 2 * pairs * item + pairs
        return AttentionCost(
            input_bytes=inputs,
            output_bytes=outputs * item,
            score_bytes=pairs * item,
            probability_bytes=pairs * item,
            forward_auxiliary_bytes=pairs * item + pairs,
            saved_bytes=inputs + pairs * item,
            gradient_bytes=inputs,
            backward_auxiliary_bytes=max(3 * pairs * item - inputs, contracted),
            forward_operations=(2 * both + SOFTMAX_OPERATIONS) * pairs,
            backward_operations=(4 * both + SOFTMAX_OPERATIONS) * pairs,
        )
    query_block, key_block = min(blocks[0], length), min(blocks[1], source_length)
    pairs, row_updates, column_updates = _visited(length, source_length, blocks, causal)
    block = rows * query_block * key_block
    scoring = block * item + max(block, rows * query_block * d_k * item)
    if causal:
        scoring += query_block * key_block
    statistics = 2 * rows * length * item
    forward_block = max(scoring, (block + rows * query_block * d_v) * item)
    backward_block = max(
        2 * block * item,
        (block + rows * query_block * d_k + kv_rows * key_block * d_k) * item,
        ((2 * block if shared else block) + kv_rows * key_block * d_v) * item,
    )
    return AttentionCost(
        input_bytes=inputs,
        output_bytes=outputs * item,
        score_bytes=block * item,
        probability_bytes=block * item,
        # The operands are checked before anything is allocated, the output at the end.
        forward_auxiliary_bytes=max(
            statistics + max(forward_block, outputs), queries, keys, values
        ),
        saved_bytes=inputs + outputs * item + statistics,
        gradient_bytes=inputs,
        backward_auxiliary_bytes=max(backward_block, queries, keys, values),
        forward_operations=rows
        * ((2 * both + SOFTMAX_OPERATIONS) * pairs + (2 * d_v + 7) * row_updates),
        # Scores and three softmax operations are recomputed, two belong to the derivative.
        backward_operations=rows
        * (
            (2 * d_k + 4 * both + SOFTMAX_OPERATIONS) * pairs
            + 2 * d_v * length
            + d_k * row_updates
            + both * column_updates
        ),
    )


def _visited(
    length: int, source_length: int, blocks: tuple[int, int], causal: bool
) -> tuple[int, int, int]:
    """Return the scored pairs and the row and column updates over all blocks."""
    pairs = row_updates = column_updates = 0
    for start in range(0, length, blocks[0]):
        stop = min(start + blocks[0], length)
        keys = min(stop, source_length) if causal else source_length
        pairs += (stop - start) * keys
        row_updates += (stop - start) * -(-keys // blocks[1])
        column_updates += keys
    return pairs, row_updates, column_updates
