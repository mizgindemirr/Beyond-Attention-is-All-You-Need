# Autoregressive Decoding

`attention/decoding.py` evaluates causal attention layers incrementally. It works on one attention layer and given token vectors. There is no language
model, no sampling and no stack of layers.

## The repeated work

An autoregressive model produces token $t+1$ from tokens $1, \dots, t$. Its attention layers compute

$$
y_t = \mathrm{softmax}\!\left(\frac{q_t K_{\le t}^\top}{\sqrt{d_k}}\right) V_{\le t} .
$$

Without a cache, every step evaluates the whole prefix. Two kinds of work are repeated:

1. **Past outputs.** Rows $1, \dots, t-1$ of the attention matrix were computed in earlier steps and are discarded. This can be avoided without a cache by evaluating
   the last query only.
2. **Past projections.** $K_{\le t-1}$ and $V_{\le t-1}$ were computed as well. Avoiding this requires storing them.

In a stack of layers, even the first kind requires a cache: the keys of layer $l+1$ are projections of the outputs of layer $l$ at *all* positions, so without stored keys
and values all rows of all layers must be evaluated again. The experiments measure both variants for a single layer.

## Equivalence

**Claim.** Let the tokens $1, \dots, T$ be split into consecutive chunks of any sizes. Evaluating the chunks one after another with a cache gives the
outputs of one evaluation of the sequence.

**Proof.** Consider a chunk with tokens $a+1, \dots, a+m$, and assume that the cache holds $K_{\le a}$ and $V_{\le a}$. For the first chunk $a = 0$ and the
assumption is trivial. The step computes $k_s$ and $v_s$ for the tokens of the chunk from the same weights and the same inputs as the full evaluation, so that after appending the
cache holds $K_{\le a+m}$ and $V_{\le a+m}$. Query $t = a + i$ is compared with all of them, and keys with $s > t$ are masked. Its softmax therefore runs over exactly the
keys $s \le t$ of the full evaluation, with the same scores. The output is equal, and the assumption holds for the next chunk. $\square$

Every way of evaluating is a special case:

| Name | Chunk sizes |
|---|---|
| full evaluation | $(T)$ |
| token by token | $(1, 1, \dots, 1)$ |
| prefill and decode | $(P, 1, \dots, 1)$ |
| chunked | any |

For the sliding window the assumption is that the cache holds the last $\min(a, w-1)$ or more tokens, which is all that the queries of the chunk can see.

In floating point the claims hold up to rounding, because BLAS sums in an order that depends on the shapes. The tests allow 16 ε relative to the largest
output. Against PyTorch, which receives the same weights, concatenated keys and values and a mask made from absolute positions, the largest difference is
9.5 ε.

## Mask

With $a$ cached tokens and $m$ new ones, the mask of the new rows is a rectangle, not a triangle:

$$
M_{ij} = \begin{cases} 1 & j \le a + i \\ 0 & \text{otherwise} \end{cases} \qquad i = 1, \dots, m, \quad j = 1, \dots, a + m .
$$

Applying a triangular $m \times m$ mask to the chunk alone would hide the context. For $m = 1$ nothing is masked, so no causal mask is
constructed.

## Prefill and decoding

Both are the same function, but they stress a machine differently:

| | Prefill of $T$ tokens | One decoding step at length $L$ |
|---|---|---|
| Queries × keys | $T \times T$ | $1 \times L$ |
| Kernel | matrix-matrix products | matrix-vector products |
| Operations per KV element read | grows with $T$ | constant, about $2h/g$ |
| Parallel over tokens | yes | no, each input depends on the previous output |
| Typically limited by | arithmetic | memory bandwidth |

`prefill` requires an empty cache; otherwise it equals `decode`. Its memory is dominated by the $T \times T$ scores of dense attention.

## Interface

```python
cached = CachedAttention(layer)                    # reuses the weights of a causal layer
cache = cached.new_cache(batch_size, capacity=4096)
output, _ = cached.prefill(prompt, cache)          # (B, T, d_model)
output, _ = cached.decode(token, cache)            # (B, 1, d_model); or (B, m, d_model)
```

| Layer | Cache | Evaluation of a step |
|---|---|---|
| `SelfAttention`, `MultiHeadAttention`, `MultiQueryAttention`, `GroupedQueryAttention` | `KVCache` | dense scores $(B, h, m, L)$ |
| `BlockwiseAttention` | `KVCache` | blocks of $b_q \times b_k$ scores |
| `SlidingWindowAttention` | `SlidingKVCache` | scores $(B, h, m, w)$ |

The layer is stateless and may serve any number of caches. Weights are returned on request only.

## How blockwise evaluation complements a cache

The two avoid different things. The cache avoids *repeated work between steps*, and needs $O(L)$ memory that persists. Blockwise evaluation avoids *temporary memory within a
step*, and changes neither the work nor the cache.

* **Prefill** benefits: the scores shrink from $O(h T^2)$ to $O(h b_q b_k)$, while the cache receives the same keys and values.
* **Single-token decoding** hardly benefits: one query has only $h L$ scores anyway, already less than the $2 g L d_k$ elements of the cache. Blocks add interpreter overhead.
  The exception is a float16 cache, which is widened to float32 block by block and not as a whole.

## Validation

`tests/test_decoding.py` compares token-by-token, chunked and prefill-plus-decode evaluation with the layers for all architectures, dtypes, padding on either
side, position offsets, masked queries, reset, truncation and growth. `tests/test_cached_reference.py` compares with PyTorch.

## Not implemented

A Transformer with several layers, positional encodings, sampling, speculative decoding, beam search and batching of requests that start at different times.
