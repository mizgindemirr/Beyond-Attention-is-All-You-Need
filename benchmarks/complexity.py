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
    """Theoretical cost of generating token number ``position`` with a KV cache.

    The package has no KV cache. These numbers describe what one *would* cost.
    """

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


def window_pairs(length: int, left: int, right: int) -> int:
    """Return the number of query-key pairs with ``-left <= s - t <= right``."""

    def missing(reach: int) -> int:  # pairs cut off by one sequence boundary
        cut = min(reach, length)
        return cut * reach - cut * (cut - 1) // 2

    return length * (left + 1 + right) - missing(left) - missing(right)
