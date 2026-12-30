# Attention Architectures

Definitions, tensor shapes and scope of the multi-head, multi-query, grouped-query and
sliding-window mechanisms. Notation follows
[mathematical_foundations.md](mathematical_foundations.md): $h$ query heads, $g$ key/value (KV)
heads, head dimensions $d_k$ and $d_v$, query length $T$, source length $S$, batch size $B$.

## Shared structure

All layers compute

$$
[H_0; \ldots; H_{h-1}] \, W_O, \qquad
H_i = \mathrm{Attention}\big(X W_Q^{(i)},\; Y W_K^{(a(i))},\; Y W_V^{(a(i))}\big),
$$

and differ only in the assignment $a$ of query heads to KV heads.

| Mechanism | KV heads | Assignment | Class |
|---|---|---|---|
| Multi-head (MHA) | $h$ | $a(i) = i$ | `MultiHeadAttention` |
| Grouped-query (GQA) | $g$, a divisor of $h$ | $a(i) = \lfloor i g / h \rfloor$ | `GroupedQueryAttention` |
| Multi-query (MQA) | 1 | $a(i) = 0$ | `MultiQueryAttention` |

GQA with $g = h$ is MHA, and with $g = 1$ it is MQA. The three classes share the projection,
masking and head-splitting helpers but form their score products separately, so that the tests
of these identities compare different code paths.

## Shapes and parameters

Shapes without the batch dimension; parameters without biases for $d_q = d_s = d$ and
$d_k = d_v = d / h$.

| | MHA | GQA | MQA |
|---|---|---|---|
| $W_Q$ | $(d, h d_k)$ | $(d, h d_k)$ | $(d, h d_k)$ |
| $W_K$ | $(d, h d_k)$ | $(d, g d_k)$ | $(d, d_k)$ |
| $W_V$ | $(d, h d_v)$ | $(d, g d_v)$ | $(d, d_v)$ |
| $W_O$ | $(h d_v, d)$ | $(h d_v, d)$ | $(h d_v, d)$ |
| Queries | $(h, T, d_k)$ | $(g, h/g, T, d_k)$ | $(h, T, d_k)$ |
| Keys | $(h, S, d_k)$ | $(g, 1, S, d_k)$ | $(1, S, d_k)$ |
| Values | $(h, S, d_v)$ | $(g, 1, S, d_v)$ | $(1, S, d_v)$ |
| Scores and weights | $(h, T, S)$ | $(h, T, S)$ | $(h, T, S)$ |
| Parameters | $4 d^2$ | $2 d^2 (1 + g/h)$ | $2 d^2 (1 + 1/h)$ |

The axes of length one are broadcast by the matrix product. KV heads are never copied per
query head, which a test verifies by measuring allocations. **Every mechanism computes $h$
score matrices.** Sharing KV heads reduces the KV tensors and the KV projections, not the
scores.

## Masks and special cases

All three layers accept the same masks. `key_padding_mask` $(B, S)$ and `attention_mask`, which
broadcasts to $(B, T, S)$, are combined with the causal mask by logical AND and shared by all
heads. Masks with a head axis are rejected.

Key padding and query padding are separate concepts. `key_padding_mask` hides padded positions
from all queries, but outputs *at* padded query positions are still computed. To zero them as
well, pass `attention_mask=expand_query_padding_mask(valid)`. A query without any admissible key
has zero weights and zero head outputs; the layer output is then zero, or the bias of $W_O$.

## Sliding-window attention

Query $t$ attends to the existing keys in $[t - l, t + r]$:

| Variant | Window size $w$ | $l$ | $r$ | Band width $W$ |
|---|---|---|---|---|
| Causal | $w \ge 1$ | $w - 1$ | 0 | $w$ |
| Bidirectional | even $w \ge 2$ | $w/2$ | $w/2$ | $w + 1$ |

At the boundaries the window is truncated, and the remaining weights are normalised over the
keys that exist.

**Dense reference** (`sliding_window_attention_dense`). Full attention with a banded mask. All
$T^2$ scores are computed.

**Local implementation** (`sliding_window_attention`). Keys and values are padded by $l$ rows
before and $r$ rows after the sequence. Strided views then present the $W$ keys of every query
without copying them, and each query is evaluated as a sequence of length one:

$$
(T, 1, d_k) \times (T, d_k, W) \to (T, 1, W), \qquad (T, 1, W) \times (T, W, d_v) \to (T, 1, d_v).
$$

No $T \times T$ array is created. The weights are returned as a band $(T, W)$;
`band_to_dense` expands them. The cost depends on $W$ even if $w > T$, in which case full
attention is the better choice.

`SlidingWindowAttention` applies either implementation to the projections of a
`MultiHeadAttention` layer.

## Relation to the original papers

| Paper | Contribution of the paper | Implemented here | Not implemented here |
|---|---|---|---|
| Vaswani et al., 2017 | Transformer, scaled dot-product and multi-head attention | The attention mechanisms and their backward passes | Encoder, decoder, training of a Transformer |
| Shazeer, 2019 | Multi-query attention for incremental decoding | Forward and backward computation, incremental decoding with a KV cache | Quality evaluation |
| Ainslie et al., 2023 | Grouped-query attention and conversion of multi-head checkpoints | Forward and backward computation, incremental decoding, evaluation of layers with pretrained weights | Checkpoint conversion, uptraining |
| Beltagy et al., 2020 | Sliding-window, dilated and global attention for long documents | The bidirectional sliding window; the causal window is an addition of this repository | Dilated and global attention, pretrained models |

The papers report the quality and speed of trained models on accelerators. Nothing in this
repository reproduces or tests those results.

## References

* A. Vaswani et al. Attention Is All You Need. 2017. arXiv:1706.03762.
* N. Shazeer. Fast Transformer Decoding: One Write-Head is All You Need. 2019. arXiv:1911.02150.
* J. Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
  Checkpoints. 2023. arXiv:2305.13245.
* I. Beltagy, M. E. Peters, A. Cohan. Longformer: The Long-Document Transformer. 2020.
  arXiv:2004.05150.
