# Complexity of Cached Inference

Theory first, with the assumptions stated; measurements are in [cache_benchmark_results.md](cache_benchmark_results.md). All formulas are implemented in
`benchmarks/complexity.py` and tested against tensor sizes or hand calculations.

## Assumptions

* One causal self-attention layer without biases, model width $d$, $h$ query heads, $g$ key/value heads, $d_k = d_v = d/h$, batch size $B$.
* A product of $(m, n)$ and $(n, p)$ matrices counts as $2mnp$ operations, the softmax as five operations per score.
* $P = 2d^2(1 + g/h)$ is the number of parameters; projecting one token, output projection included, takes $2P$ operations.
* Operation counts are not times. They ignore memory traffic, interpreter overhead and the different speed of kernels.

## Time

| Phase | Operations | Order |
|---|---|---|
| Prefill of $T$ tokens | $2BTP + BhT^2(4d/h + 5)$ | $O(T d^2 + T^2 d)$ |
| One token at length $L$, cached | $2BP + BhL(4d/h + 5)$ | $O(d^2 + L d)$ |
| Chunk of $m$ tokens that ends at length $L$, cached | $2BmP + BhmL(4d/h + 5)$ | $O(m d^2 + m L d)$ |
| One token at length $L$, last query only, keys and values projected again | cached $+\, 4B(L-1) \cdot 2 d^2 g/h$ | $O(L d^2)$ |
| One token at length $L$, whole layer evaluated again | $2BLP + BhL^2(4d/h + 5)$ | $O(L d^2 + L^2 d)$ |
| One token, sliding window $w$, cached | $2BP + Bh\min(L, w)(4d/h + 5)$ | $O(d^2 + w d)$ |

$L$ includes the new token. A chunk is scored against all $L$ keys, including those of its own future tokens, which are masked.

**A cached step does not take constant time.** The cache removes the terms $L d^2$ and $L^2 d$. The term $L d$ remains, because the new query must be
compared with every key and the output is a sum over every value. Only a bounded context, such as a sliding window, makes the step independent of the
sequence length, and that is a different function.

**Whole generation.** Decoding $n$ tokens after a prompt of $P_0$ tokens, with $N = P_0 + n$, sums the steps:

$$
\text{cached: } O\bigl(n d^2 + n N d\bigr), \qquad
\text{uncached: } O\bigl(n N d^2 + n N^2 d\bigr) .
$$

For $P_0 = 0$ the cached total is quadratic and the uncached total cubic in the number of tokens.

**Recomputed projections.** Without stored keys and values, step $t$ projects $t$ tokens instead of one. From $P_0$ to $N$ tokens these are

$$
\sum_{t=P_0+1}^{N} t = \frac{N(N+1) - P_0(P_0+1)}{2}
$$

projected tokens instead of $n$. For $P_0 = 1024$ and $n = 64$ that is 67,616 instead of 64.

## Memory of the cache

Each token contributes one key and one value per key/value head:

$$
\boxed{\; M_\text{logical} = N_\text{layers} \, B \, L \, g \, (d_k + d_v) \, b \;} \qquad
M_\text{allocated} = N_\text{layers} \, B \, C \, g \, (d_k + d_v) \, b
$$

with $b$ bytes per number, the stored length $L$ and the capacity $C \ge L$. The formula holds exactly for the arrays of this package. The validity mask adds $B C$ bytes
and is reported separately. The size does not depend on $h$ or on the number of queries.

| Variant | $g$ | Relative to multi-head |
|---|---|---|
| Multi-head | $h$ | 1 |
| Grouped-query | $g$ | $g / h$ |
| Multi-query | 1 | $1 / h$ |
| Sliding window | any | $\min(L, w) / L$, allocated $w / L$ |

**Several layers.** Every layer has its own cache; keys of different layers have nothing in common. This package implements single layers, so the factor $N_\text{layers}$ is
theory. As an example, take 32 layers, 32 query heads of width 128, one sequence of 8192 tokens and float16:

| $g$ | Cache |
|---|---|
| 32 | 4 GiB |
| 8 | 1 GiB |
| 1 | 128 MiB |

These sizes are per sequence and grow linearly with batch size and length. The weights exist once.

## Temporary memory

| | Scores and weights of a step |
|---|---|
| Prefill, dense | $B h T^2$ |
| Prefill, blockwise | $B h b_q b_k$ |
| One token, dense | $B h L$ |
| One token, sliding window | $B h w$ |

For one token, the $h L$ scores are fewer than the $2 g L d_k$ numbers of the cache as long as $d_k > h / (2g)$. For a prompt, the $h T^2$ scores exceed the cache
as soon as $T > 2 d_k \, g / h$, for multi-head attention with $d_k = 64$ after 128 tokens.

## Memory bandwidth

A cached step reads every key and value once and performs, apart from the projections, $BhL(4d/h + 5)$ operations. Relative to the $2BLg\,d/h$ numbers of the cache this is

$$
\frac{h (4 d/h + 5)}{2 g d / h} \approx \frac{2h}{g} \quad \text{operations per number read.}
$$

For multi-head attention these are about two operations for four bytes in float32. Processors perform many more operations per second than they can load numbers from main memory, so
once the cache does not fit into the processor caches, the step is limited by the bandwidth $\beta$:

$$
t_\text{step} \gtrsim M_\text{logical} / \beta .
$$

Batching does not help, because every sequence has its own cache. A batch reuses the weights, but not the keys and values. In prefill, by contrast, every key is used by $T$ queries per read. This is the reason why decoding is called memory-bound and
prefill compute-bound. Shazeer (2019) derives the ratio of memory accesses to operations and proposes multi-query attention for this reason.

**Grouped-query attention** divides both $M_\text{logical}$ and the traffic by $h/g$ and multiplies the operations per number read by the same factor, while the arithmetic for scores stays the
same. Ainslie et al. (2023) motivate it with the bandwidth for loading keys and values and report a quality close to multi-head attention at a speed close to multi-query
attention. Llama 2 34B and 70B (Touvron et al., 2023) and Mistral 7B (Jiang et al., 2023, 8 key/value heads for 32 query heads) use it. Pope et al. (2022) analyse
the two phases separately and quantify the effect of multi-query attention on accelerators.

What this NumPy implementation shows of these effects is measured in [cache_benchmark_results.md](cache_benchmark_results.md#multi-head-grouped-query-and-multi-query-attention).

## Choice of the allocation

Reserving the maximum length for every sequence needs no copies, but wastes $C - L$ slots. Kwon et al. (2023) report that in serving systems of that time only 20 to 38 % of the memory reserved for caches
held tokens, and propose paging. Paging is not implemented here. The costs of the strategies that are implemented are derived in [kv_cache.md](kv_cache.md#growth).

## References

* N. Shazeer. Fast Transformer Decoding: One Write-Head is All You Need. 2019. [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
* R. Pope, S. Douglas, A. Chowdhery, J. Devlin, J. Bradbury, A. Levskaya, J. Heek, K. Xiao, S. Agrawal, J. Dean. Efficiently Scaling Transformer Inference. 2022.
  [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
* J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. 2023.
  [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
* H. Touvron et al. Llama 2: Open Foundation and Fine-Tuned Chat Models. 2023. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
* A. Q. Jiang et al. Mistral 7B. 2023. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
* W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. Efficient Memory Management for Large Language Model Serving with
  PagedAttention. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
