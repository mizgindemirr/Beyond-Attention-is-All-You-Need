# Key/Value Caches

`attention/cache.py` and `attention/sliding_cache.py` store the keys and values of past tokens. How a layer uses them is described in
[autoregressive_decoding.md](autoregressive_decoding.md), the cost in [inference_complexity.md](inference_complexity.md), measurements in
[cache_benchmark_results.md](cache_benchmark_results.md).

## Why a cache is possible

In causal self-attention, $k_s = x_s W_K$ and $v_s = x_s W_V$ depend on token $s$ only, and the output of token $t$ depends on tokens $s \le t$ only. A token
that arrives later changes neither the keys and values of earlier tokens nor their outputs. They can be stored instead of being computed again.
Queries of past tokens are never needed again and are not stored.

This fails without causality: a bidirectional output depends on future tokens. `CachedAttention` therefore rejects layers that are not causal.

## `KVCache`

| Buffer | Shape | |
|---|---|---|
| keys | $(B, g, C, d_k)$ | $g$ key/value heads, not $h$ query heads |
| values | $(B, g, C, d_v)$ | |
| validity mask | $(B, C)$, boolean | `False` for padding |

The first $L$ of $C$ slots are in use. $L$ is the *length*, $C$ the *capacity*.

| Property | Meaning |
|---|---|
| `nbytes` | logical size: $B g L (d_k + d_v)$ elements |
| `allocated_nbytes` | physical size: the same with $C$ |
| `mask_nbytes` | $B C$ bytes, listed separately |
| `position`, `positions` | absolute position of the next token and of the stored tokens |
| `valid_lengths` | number of real tokens per sequence |
| `keys`, `values`, `valid` | read-only views of the used part, no copies |

| Method | Effect | Cost |
|---|---|---|
| `append(key, value, key_padding_mask)` | store $m \ge 1$ tokens | $O(m)$, plus reallocation if the buffer grows |
| `truncate(length)` | forget the newest tokens | $O(1)$ |
| `reset(start_position)` | forget everything, keep the buffers | $O(1)$ |
| `reserve(capacity)` | enlarge the buffers in advance | copies the stored tokens |

**Heads.** Multi-query and grouped-query layers store $g < h$ heads. Nothing is replicated when they are used: the $r = h/g$ query heads of a group are
evaluated as $r m$ queries of one matrix product.

**Failures.** All arguments are checked before anything is written. If a later stage of a decoding step fails, for example by overflow, the cache
keeps the tokens, the length and the positions it had before the call. A buffer that grew during the call keeps its new capacity.

## Growth

By default the capacity is fixed, and exceeding it raises `ValueError`. With `growth_factor` $f > 1$, a full buffer is replaced by one of at least $f C$
slots.

*Copies.* Let the capacities be $C_0 < C_1 < \dots < C_n$ with $C_{i+1} \ge f C_i$, and let $N > C_{n-1}$ tokens be appended one by one. Each
reallocation copies the $C_i$ stored tokens, in total

$$
\sum_{i=0}^{n-1} C_i \le C_{n-1} \sum_{j \ge 0} f^{-j} = C_{n-1} \frac{f}{f - 1} < N \frac{f}{f-1} .
$$

The amortised cost per token is constant: at most two copies for $f = 2$ and three for $f = 1.5$. Concatenation allocates a new array for every token and copies
$\sum_{t=1}^{N-1} t = N(N-1)/2$ tokens.

*Memory.* The unused part is at most a fraction $1 - 1/f$ of the buffer, up to rounding of the capacity. During a reallocation the old and the new buffer coexist. The capacity known in
advance is therefore the best choice: no copies, no temporary peak.

## `SlidingKVCache`

For a causal window of $w$ tokens, a key is needed for $w$ steps. The cache is a ring of $w$ slots. The token number $i$ since the last reset, with the
absolute position $p = p_0 + i$, is stored in slot

$$
\mathrm{slot}(i) = i \bmod w ,
$$

where it overwrites token $i - w$. That token is outside the window of token $i$ and of all later ones, so nothing that is still
needed is lost. For $w = 4$ after ten tokens:

| Slot | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Position | 8 | 9 | 6 | 7 |

`slot_positions` returns this row, `positions` the chronological order 6, 7, 8, 9, and `evicted` the number 6.

* `physical()` returns the buffers in slot order without copying. A single query attends to *all* stored tokens, and attention is invariant
  under a common permutation of keys and values, so the order does not matter. The outputs differ from the chronological ones only by the order of
  summation, that is, by rounding.
* `chronological(count)` returns the tokens from old to new. It is a view if they are contiguous and a copy otherwise.
* The cache cannot be truncated: the tokens that would become visible again have been overwritten.

A chunk of $m > 1$ tokens needs up to $w - 1 + m$ keys, more than the ring holds. The keys of the window of the first new token are read before the ring is
overwritten.

Mistral 7B (Jiang et al., 2023) uses the same storage rule under the name rolling buffer cache.

## Positions and padding

All sequences of a batch advance together. The slot $i$ has the absolute position `start_position + i` in every sequence. The causal rule compares
absolute positions: a query at $p$ sees keys at positions $\le p$, in a sliding window additionally $> p - w$. The attention layers of this package have no positional encoding;
a model that adds one must use `positions` and not the indices within a chunk, which restart at zero in every call.

Sequences of different lengths are padded. Left padding aligns the ends of the prompts, right padding their beginnings; both work, since padded slots are
excluded by the mask and not by their position. Padding occupies memory, counts as part of the length and takes up slots of a sliding window. A
query whose keys are all masked returns zero, as in all layers of this package.

## Precision

The cache has its own dtype. `new_cache(dtype=np.float16)` for a float32 layer rounds every key and value once when it is stored; scores, softmax and output are
computed in float32. Values that round to more than 65504, i.e. from 65520 on, raise `FloatingPointError` instead of becoming infinite. The consequences are analysed in
[cache_benchmark_results.md](cache_benchmark_results.md#precision).

## Not implemented

Paged allocation, quantised integers, sharing of common prefixes, beam search, offloading and distribution over devices.
