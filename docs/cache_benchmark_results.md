# Measurements of Cached Decoding

AMD Ryzen 9 7900, Windows 11, Python 3.12.10, NumPy 2.5.4, OpenBLAS 0.3.34. **One BLAS thread**, float32 and batch size one unless stated otherwise. The procedures are
described in [benchmark_methodology.md](benchmark_methodology.md#cached-decoding), the theory in [inference_complexity.md](inference_complexity.md).

These are measurements of a NumPy implementation on a CPU. A decoding step has a fixed overhead of roughly 0.08 ms for interpreted code and validation, and the kernels of
an accelerator behave differently. Ratios between methods do not carry over to GPUs.

## Cached and uncached decoding

$d = 256$, $h = 8$, 64 new tokens after a prompt. All methods return the same outputs. *Last query* evaluates one query per step without a cache, but projects the keys and values of the whole prefix again.
*Peak* are the allocations during the decoding phase; the cache is allocated before and listed in its own column.

| Prompt | Method | Prefill, ms | Decoding, ms | Tokens/s | Speed-up | Ratio of operations | Peak, MiB | Cache, MiB |
|---|---|---|---|---|---|---|---|---|
| 256 | full prefix | 3.1 | 231 | 277 | 1 | 1 | 5.27 | 0 |
| 256 | last query | 3.14 | 42.4 | 1,511 | 5.45 | 3.15 | 0.734 | 0 |
| 256 | cached | 3.32 | 6.31 | 10,147 | 36.6 | 289 | 0.039 | 0.625 |
| 256 | cached, $m = 8$ | 3.17 | 1.59 | 40,310 | 145 | 288 | 0.147 | 0.625 |
| 1024 | full prefix | 38.9 | 2,735 | 23 | 1 | 1 | 50.6 | 0 |
| 1024 | last query | 39.3 | 154 | 416 | 17.8 | 6.26 | 2.44 | 0 |
| 1024 | cached | 37.3 | 8.38 | 7,635 | 326 | 1,057 | 0.083 | 2.12 |
| 1024 | cached, $m = 8$ | 36.9 | 3.44 | 18,631 | 796 | 1,054 | 0.380 | 2.12 |

* **The cache saves more than unnecessary queries.** Evaluating only the last query already makes decoding 5.45 and 17.8 times faster than evaluating the whole layer. Storing the keys and values
  gives another factor of 6.72 and 18.4. This part is the repeated projection of old tokens with its validation and temporary arrays.
* **The speed-up grows with the context**, from 36.6 at 256 to 326 at 1024 prompt tokens, because the uncached cost is quadratic. It is far below the ratio of the operations (289 and 1,057),
  because at this size a cached step consists mostly of fixed overhead.
* **Prefill is not accelerated.** Its latency agrees with that of the layer within 8 %. The cache only helps afterwards.
* **Chunks** of eight tokens have a 2.4 to 4.0 times higher throughput than single tokens, because the overhead is shared and matrix products replace matrix-vector products. A generating model cannot use this: the next token is unknown.
* **Errors.** The outputs differ from one evaluation of the sequence by at most 3.9e-7. The normalised error against float64 is 2.8e-7 to 3.0e-7 for every method, so the cache does not add an error of its own.

Latency of the first step after the prompt, mean, median and 95th percentile over all steps of 7 repetitions, in milliseconds:

| Prompt | Method | First | Mean | Median | Std | P95 |
|---|---|---|---|---|---|---|
| 256 | full prefix | 3.06 | 3.62 | 3.63 | 0.300 | 4.08 |
| 256 | last query | 0.704 | 0.664 | 0.664 | 0.044 | 0.720 |
| 256 | cached | 0.135 | 0.098 | 0.095 | 0.011 | 0.115 |
| 256 | cached, $m = 8$ | 0.239 | 0.199 | 0.192 | 0.022 | 0.242 |
| 1024 | full prefix | 40.1 | 42.8 | 42.5 | 2.56 | 47.4 |
| 1024 | last query | 2.63 | 2.41 | 2.39 | 0.072 | 2.52 |
| 1024 | cached | 0.316 | 0.131 | 0.121 | 0.032 | 0.203 |
| 1024 | cached, $m = 8$ | 0.605 | 0.436 | 0.439 | 0.088 | 0.606 |

## Multi-head, grouped-query and multi-query attention

$d = 512$, $h = 16$, one token at a fixed context $L$, capacity $2L$. Measured tensor sizes equal the formula in all cells.
*Traffic* is the logical size of the cache divided by the latency of the step.

| $L$ | $g$ | Parameters | Cache, MiB | Allocated, MiB | Median, ms | P95, ms | Tokens/s | Operations, M | Traffic, GB/s |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 16 | 1,048,576 | 4 | 8 | 0.259 | 0.486 | 3,854 | 4.28 | 16.2 |
| 1024 | 8 | 786,432 | 2 | 4 | 0.265 | 0.445 | 3,773 | 3.75 | 7.91 |
| 1024 | 4 | 655,360 | 1 | 2 | 0.202 | 0.302 | 4,944 | 3.49 | 5.18 |
| 1024 | 2 | 589,824 | 0.500 | 1 | 0.178 | 0.262 | 5,634 | 3.36 | 2.95 |
| 1024 | 1 | 557,056 | 0.250 | 0.500 | 0.160 | 0.243 | 6,256 | 3.29 | 1.64 |
| 4096 | 16 | 1,048,576 | 16 | 32 | 0.586 | 0.641 | 1,707 | 10.8 | 28.6 |
| 4096 | 8 | 786,432 | 8 | 16 | 0.751 | 0.811 | 1,332 | 10.3 | 11.2 |
| 4096 | 4 | 655,360 | 4 | 8 | 0.506 | 0.543 | 1,976 | 10 | 8.29 |
| 4096 | 2 | 589,824 | 2 | 4 | 0.446 | 0.476 | 2,241 | 9.9 | 4.7 |
| 4096 | 1 | 557,056 | 1 | 2 | 0.359 | 0.378 | 2,782 | 9.83 | 2.92 |
| 16384 | 16 | 1,048,576 | 64 | 128 | 2.16 | 2.5 | 462 | 37 | 31 |
| 16384 | 8 | 786,432 | 32 | 64 | 3.61 | 3.81 | 277 | 36.4 | 9.29 |
| 16384 | 4 | 655,360 | 16 | 32 | 2.19 | 2.29 | 456 | 36.2 | 7.65 |
| 16384 | 2 | 589,824 | 8 | 16 | 1.52 | 1.6 | 656 | 36 | 5.5 |
| 16384 | 1 | 557,056 | 4 | 8 | 1.22 | 1.31 | 817 | 36 | 3.43 |

* **Memory** falls exactly by $h/g$.
* **Latency** falls far less: multi-query attention stores one sixteenth and takes 57 % of the time of multi-head attention at $L = 16384$. The scores, the softmax and the products with $V$ still exist once
  per query head.
* **Bandwidth.** Multi-head attention needs 31 GB/s at $L = 16384$. A single thread reads a large array at 53 GB/s in a dot product. Multi-head decoding uses more than half of what memory delivers, so memory traffic is a substantial part of the step. For multi-query attention (3.4 GB/s) it is not.
* **Eight key/value heads are slower than sixteen.** This is a property of the matrix library, not of grouped-query attention. With one query head per key/value head, the score product is a matrix-vector product. With two, it becomes a matrix-matrix product with
  two rows, and OpenBLAS behaves as if it first copied the keys into packed blocks. The product alone, for one key/value head of width 32, in microseconds:

| Queries | $L = 1024$, one product | row by row | $L = 4096$, one product | row by row | $L = 16384$, one product | row by row |
|---|---|---|---|---|---|---|
| 1 | 2.8 | 3.3 | 8.1 | 8.6 | 29.8 | 30.6 |
| 2 | 9.1 | 6.2 | 31.7 | 16.8 | 130 | 60.5 |
| 4 | 9.3 | 11.7 | 34 | 33.2 | 138 | 121 |
| 8 | 11.2 | 23 | 43.1 | 66.1 | 182 | 240 |
| 16 | 14.7 | 45.8 | 68.3 | 131 | 387 | 484 |

  Two queries cost 4.4 times as much as one at $L = 16384$, and more than two separate products. The copy pays off from about four to eight queries. The implementation keeps the single product for all $r$, because the crossover depends on the library
  and the processor.

## Context length

$d = 256$, $h = 8$. Median latency of one step in milliseconds and, after the slash, the peak of the allocations in MiB:

| $L$ | Cached | Cached, blockwise | Last query | Full prefix | Full prefix, blockwise | Cache, MiB |
|---|---|---|---|---|---|---|
| 128 | 0.092 / 0.016 | 0.114 / 0.019 | 0.339 / 0.289 | 1.2 / 1.3 | 1.27 / 1.17 | 0.250 |
| 256 | 0.099 / 0.024 | 0.121 / 0.027 | 0.580 / 0.575 | 3 / 3.63 | 3.08 / 3.58 | 0.500 |
| 512 | 0.120 / 0.040 | 0.179 / 0.028 | 1.27 / 1.14 | 9.38 / 12.3 | 7.7 / 4.63 | 1 |
| 1024 | 0.145 / 0.071 | 0.254 / 0.028 | 2.32 / 2.29 | 39.3 / 45 | 21.8 / 6.67 | 2 |
| 2048 | 0.198 / 0.102 | 0.437 / 0.029 | 4.49 / 4.57 | 159 / 174 | 67.3 / 12.6 | 4 |
| 4096 | 0.408 / 0.165 | 0.946 / 0.030 | 9.74 / 9.13 | 631 / 684 | 237 / 25.3 | 8 |
| 8192 | 0.704 / 0.319 | 1.81 / 0.032 | 20 / 18.3 | 2,431 / 2,712 | 888 / 50.5 | 16 |
| 16384 | 1.16 / 0.631 | 3.28 / 0.035 | 42 / 36.5 | excluded | 3,403 / 101 | 32 |

**Not measured:** dense evaluation of the whole prefix at $L = 16384$. Its tensors would take 10.3 GiB, more than the budget of 8 GiB. No value is estimated in its place.

Exponents $a$ of $\text{cost} \propto L^a$ for $L \ge 1024$:

| Method | Points | Latency | Peak | Operations |
|---|---|---|---|---|
| cached | 5 | 0.78 | 0.79 | 0.87 |
| cached, blockwise | 5 | 0.94 | 0.08 | 0.87 |
| last query | 5 | 1.05 | 1.00 | 1.00 |
| full prefix | 4 | 1.98 | 1.97 | 1.84 |
| full prefix, blockwise | 5 | 1.83 | 0.98 | 1.74 |

* A cached step is **not constant**: from $L = 1024$ to 16384 it becomes 8.0 times slower. The exponent is below one because of the constant overhead.
* Latencies without a cache grow linearly for the last query and quadratically for the whole layer. At $L = 8192$, the cache is 3,455 times faster than evaluating the whole layer, and 28 times faster than evaluating the last query.
* **Blockwise evaluation helps prefill.** *Full prefix* is also the cost of a prefill. At $L = 8192$, blocks reduce its peak from 2,712 to 50.5 MiB and its latency from 2.43 to 0.89 s.
* **It does not help single-token steps.** The step is 2.8 times slower at $L = 16384$. It saves 0.6 MiB of temporary memory next to a cache of 32 MiB.

**Warm and cold caches.** The latency of the same step depends on what the processor did before. Immediately after an identical step, and after reading 128 MiB of unrelated memory:

| $L$ | Cache, MiB | Warm, ms | Cold, ms |
|---|---|---|---|
| 1024 | 2 | 0.144 | 0.201 |
| 4096 | 8 | 0.279 | 0.334 |
| 16384 | 32 | 0.827 | 1.08 |

In the table above, the methods take turns and displace each other's data. The step at $L = 4096$ takes 0.408 ms there, but 0.218 ms in the experiment on long sequences below, where little else runs in between. This is more than the difference between warm and cold, so other, unidentified causes contribute. Latencies of cached steps are therefore only comparable within one
table. In a model with many layers, the caches of the other layers displace the data in the same way.

## Sliding window

$d = 256$, $h = 8$, token by token with a ring buffer that has wrapped. *Contiguous* is full attention over the same number of keys in a `KVCache`: the same arithmetic without a ring.
Latencies in microseconds:

| $w$ | Cache, MiB | Step | P95 | Contiguous | Ring overhead | Copy in order | Append, filling | Append, evicting | Append, contiguous |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.062 | 92.0 | 105.0 | 82.8 | 9.3 | 5.8 | 9.4 | 9.6 | 7.7 |
| 64 | 0.125 | 91.4 | 95.6 | 82.3 | 9.0 | 6.7 | 9.6 | 9.8 | 7.8 |
| 128 | 0.250 | 94.2 | 102.2 | 84.2 | 10.1 | 8.6 | 9.6 | 9.7 | 7.7 |
| 256 | 0.500 | 99.6 | 104.9 | 89.4 | 10.2 | 14.0 | 9.3 | 9.4 | 7.4 |
| 512 | 1 | 110.7 | 123.0 | 101.1 | 9.6 | 256.8 | 9.5 | 9.5 | 7.5 |
| 1024 | 2 | 131.4 | 145.7 | 120.7 | 10.7 | 501.3 | 9.6 | 9.6 | 7.6 |

* **Memory** is constant and equals the formula.
* **The ring costs about 9 to 11 µs per step**, independent of the window. It consists of index arithmetic in Python.
* **Eviction is free.** Storing a token that evicts another takes as long as storing one in an empty slot. A contiguous cache is about 2 µs faster.
* **Reading in physical order matters.** Restoring the chronological order copies the window. From 512 tokens on, this takes longer than the whole step. The jump between 256 and 512 is probably caused by the allocator, which requests large arrays from the operating system every time.
* **Equivalence.** Over 2,500 tokens, the outputs differ from the local implementation by at most 1.9e-6 for single tokens and by 0 for chunks of 100, which run the same products.

A long sequence with $w = 256$, compared with a cache that keeps everything:

| Tokens | Ring, MiB | Full, MiB | Ring step, µs | Full step, µs |
|---|---|---|---|---|
| 256 | 0.500 | 0.500 | 101 | 90.8 |
| 1,024 | 0.500 | 2 | 102 | 120 |
| 4,096 | 0.500 | 8 | 102 | 218 |
| 16,384 | 0.500 | 32 | 130 | 787 |
| 65,536 | 0.500 | 128 | 152 | 3,676 |

The latency of the ring rises slightly although it does the same work, probably because the growing full cache displaces its data. The two caches compute **different functions**: the ring forgets tokens outside the window.

## Precision

$d = 256$, $h = 8$, parameters and inputs representable in float16. Error of 16 decoded tokens as Frobenius norm relative to float64, mean over 3 replicates:

| Layer | Cache | Error, $L = 128$ | Error, $L = 1024$ | Error, $L = 4096$ | Cache, $L = 4096$, MiB | Step, ms | Step peak, MiB |
|---|---|---|---|---|---|---|---|
| float64 | float64 | reference | reference | reference | 16 | 0.878 | 0.291 |
| float64 | float32 | 3.4e-8 | 2.6e-8 | 1.6e-8 | 8 | 2.72 | 8.27 |
| float64 | float16 | 3.1e-4 | 2.1e-4 | 1.3e-4 | 4 | 4.6 | 8.27 |
| float32 | float32 | 4.2e-7 | 3.9e-7 | 4.2e-7 | 8 | 0.466 | 0.163 |
| float32 | float16 | 3.1e-4 | 2.1e-4 | 1.3e-4 | 4 | 3.82 | 4.14 |
| float16 | float16 | 4.7e-4 | 4.2e-4 | 3.8e-4 | 4 | 4.12 | 4.13 |

* **float32** storage has no visible effect. A float32 layer has an error of about 4e-7, most of it from arithmetic: a float64 layer with a float32 cache is 12 to 26 times better, depending on the length.
* **float16 storage dominates the error.** A float32 and a float64 layer have the same error with a float16 cache. It is 303 to 724 times larger than with float32, of the order of the rounding error $2^{-11} \approx 4.9 \cdot 10^{-4}$, and does not grow with the length in this range.
* **Memory** halves, but **latency** rises 8 times at $L = 4096$. NumPy converts float16 in software, and the whole cache is widened in every step, which also needs 4.1 MiB of temporary memory. Hardware with native float16 arithmetic behaves differently.
* A complete float16 layer is worse than a float32 layer with a float16 cache, since its queries and outputs are rounded as well.

**Accumulation.** Errors of storing are harmless compared with those of *summing* in float16. One query over $L$ float16 scores and values, adding the terms one after another:

| Scores | $L$ | Exact sum | Sum in float16 | Error, float16 | Error, float32 | Error, package (float32, rounded) |
|---|---|---|---|---|---|---|
| flat | 128 | 128 | 128 | 1.3e-3 | 2.3e-8 | 2.0e-4 |
| flat | 1024 | 1,024 | 1,024 | 3.9e-3 | 1.1e-7 | 2.0e-4 |
| flat | 4096 | 4,096 | 2,048 | 9.9e-1 | 3.0e-7 | 2.0e-4 |
| flat | 16384 | 16,384 | 2,048 | 3.0e0 | 1.0e-6 | 2.3e-4 |
| random | 128 | 13.4 | 13.3 | 3.2e-3 | 2.8e-7 | 2.1e-4 |
| random | 1024 | 67.5 | 67.2 | 3.4e-3 | 6.4e-7 | 2.5e-4 |
| random | 4096 | 149 | 132 | 5.3e-2 | 7.3e-7 | 2.3e-4 |
| random | 16384 | 773 | 441 | 1.9e-1 | 2.0e-6 | 2.5e-4 |

With equal scores all exponentials are one, and the sum stops at 2048: the next float16 number is 2050, and adding one is rounded away. At $L = 16384$ the normaliser is wrong by a factor of eight. The package accumulates float16 operands in float32 and rounds once, which keeps the error at the level of a single
rounding.

These numbers describe rounding errors of random layers. They do not show how a trained model reacts to them.

## Allocation

Appending $N$ tokens one at a time, $B = 1$, $g = 8$, $d_k = d_v = 32$, without any attention. *Worst* is the slowest append of a sequence, median over repetitions. *Traced peak* are allocations; *process* is the growth of the peak resident memory of a new process:

| $N$ | Strategy | Total, ms | Append median, µs | P95, µs | Worst, µs | Copied tokens | Logical, MiB | Allocated, MiB | Traced peak, MiB | Process, MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | concatenate | 48.3 | 18.8 | 273 | 385 | 523,776 | 2 | 2 | 3 | 8.67 |
| 1024 | preallocated | 6.86 | 6.2 | 6.8 | 54.6 | 0 | 2 | 2 | 2.01 | 2.02 |
| 1024 | growth 1.5 | 8.32 | 6.3 | 7.9 | 650 | 2,754 | 2 | 2.72 | 4.55 | 3.73 |
| 1024 | growth 2 | 7.43 | 6.2 | 8.4 | 314 | 1,008 | 2 | 2 | 3.01 | 2.67 |
| 1024 | ring | 8.2 | 7.9 | 8.2 | 26.4 | 0 | 0.500 | 0.500 | 0.505 | 0.383 |
| 4096 | concatenate | 2,278 | 587 | 1,068 | 1,801 | 8,386,560 | 8 | 8 | 12 | 11.7 |
| 4096 | preallocated | 26.3 | 6.1 | 6.6 | 58 | 0 | 8 | 8 | 8.01 | 8.02 |
| 4096 | growth 1.5 | 30.7 | 6.2 | 7.8 | 1,051 | 9,382 | 8 | 9.2 | 15.3 | 12.8 |
| 4096 | growth 2 | 28.4 | 6.2 | 6.7 | 793 | 4,080 | 8 | 8 | 12 | 8.46 |
| 4096 | ring | 32.9 | 8 | 8.1 | 30.2 | 0 | 0.500 | 0.500 | 0.505 | 0.379 |
| 5000 | concatenate | 3,380 | 681 | 1,309 | 2,252 | 12,497,500 | 9.77 | 9.77 | 14.7 | 14.6 |
| 5000 | preallocated | 32.2 | 6.2 | 8.1 | 57.9 | 0 | 9.77 | 9.77 | 9.78 | 9.46 |
| 5000 | growth 1.5 | 38.4 | 6.3 | 8 | 1,470 | 14,092 | 9.77 | 13.8 | 23 | 18.9 |
| 5000 | growth 2 | 36 | 6.2 | 7.3 | 1,424 | 8,176 | 9.77 | 16 | 24 | 16.3 |
| 5000 | ring | 39.8 | 7.9 | 8.1 | 43.3 | 0 | 0.500 | 0.500 | 0.505 | 0.441 |

* **Concatenation** copies $N(N-1)/2$ tokens. At $N = 5000$, it takes 105 times as long as writing into a preallocated buffer, and 0.7 ms per token on average, more than a whole decoding step. For short sequences, its median append is still fast.
* **Preallocation** needs no copies and has no temporary peak, but the capacity must be known. Its slowest append takes about 0.06 ms.
* **Geometric growth** costs 8 to 21 % more time in total than preallocation, but single appends take up to 1.5 ms, when everything is copied. Its peak is 2.4 to 2.5 times the logical size at $N = 5000$. Lengths of $16 \cdot 2^k$ are the best case for doubling, because no slot stays unused.
* **The ring** has constant memory and time, and forgets.
* **Process memory** can be smaller than the traced peak: the operating system provides pages only when they are written. For doubling at $N = 5000$, the unused half of the buffer appears in the traced peak and not in the resident memory. It can also be larger, because freed memory is not returned at once.

## Reproduction

```
python -m experiments.cache_benchmark          # cache_decoding, cache_architectures, cache_kernels, cache_warmth
python -m experiments.decoding_scaling         # decoding_scaling, _exponents, _excluded
python -m experiments.sliding_cache_analysis   # sliding_cache, sliding_cache_long
python -m experiments.cache_precision          # cache_precision, cache_accumulation
python -m experiments.cache_allocation         # cache_allocation
```

All files are in `experiments/results/`, each experiment with a `*_environment.csv`. Sizes, operation counts, copies and errors are deterministic on the same machine; latencies are not.
