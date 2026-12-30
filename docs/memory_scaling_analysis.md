# Memory Scaling Analysis

This document compares dense and blockwise attention: which memory each needs in theory, what was measured, how block sizes and
recomputation influence the result, and what the comparison does not show. Derivations are in
[blockwise_attention.md](blockwise_attention.md) and [memory_efficient_backward.md](memory_efficient_backward.md).

All measurements were made on one CPU thread (AMD Ryzen 9 7900, NumPy 2.5.4, OpenBLAS), for one attention function without
projections, one head, batch size one and float32 unless stated otherwise. $d = d_k = d_v$. Peaks are allocations recorded by
`tracemalloc` on top of the operands, in calls separate from the timed ones; see
[benchmark_methodology.md](benchmark_methodology.md#memory).

## Summary

* Blockwise attention computes the same function as dense attention with memory linear in $T$. For $T = 16384$, $d = 64$ the forward peak falls from
  1,284 to 5.14 MiB and the backward peak from 3,072 to 13 MiB.
* The number of operations remains quadratic. Measured latencies grow like $T^{ 1.99 }$ (forward) and $T^{ 1.99 }$ (backward).
* Recomputing the weights adds 25 % to the operations of the backward pass.
* Whether blockwise attention is faster depends on the problem. On this machine, with $d = 64$ and blocks of 256, the break-even length lies between about 1024 and 2048; two experiments disagree at 1024. With $d = 256$ and
  $T = 2048$, with short sequences and with small blocks, dense attention is faster.
* No block size is best for all lengths and widths.

## Theory

`benchmarks/complexity.py` contains the formulas (`attention_cost`). Let $w$ be the bytes per element (4 for float32), one head,
$b_q$ and $b_k$ the block sizes.

| | Dense | Blockwise |
|---|---|---|
| Input tensors | $w (T d_k + S d_k + S d_v)$ | the same |
| Output tensor | $w T d_v$ | the same |
| Scores | $w T S$ | $w b_q b_k$ |
| Probabilities | in the buffer of the scores | in the buffer of the scores |
| Forward auxiliary | $w T S + T S$ | $2 w T + \max\{ w b_q b_k + \max(b_q b_k, \, w b_q d_k, \, w b_q d_v), \; T d_v \}$, at least $\max\{T d_k, S d_k, S d_v\}$ |
| Saved for the backward pass | input $+ \; w T S$ | input $+ \; w T d_v + 2 w T$ |
| Gradients | $w (T d_k + S d_k + S d_v)$ | the same |
| Backward auxiliary | $\approx 3 w T S$ minus the gradients | $\max\{ 2 w b_q b_k, \; w (b_q b_k + b_q d_k + b_k d_k), \; w (b_q b_k + b_k d_v), \; T d_k, \; S d_k, \; S d_v \}$ |
| Forward operations | $(2 d_k + 2 d_v + 5) \, T S$ | $+ \; (2 d_v + 7) \, T \lceil S / b_k \rceil$ |
| Backward operations | $(4 d_k + 4 d_v + 5) \, T S$ | $(6 d_k + 4 d_v + 5) \, T S \; +$ accumulation |

Terms without $w$ are boolean arrays of the finiteness checks of the operands, the scores and the results. The term $2 w T$ holds the maximum and the sum per query. Causal
blockwise attention adds a boolean mask of $b_q b_k$ elements per block and scores about half of the pairs. A dense causal mask has $T^2$
bytes and is an *input* of dense attention, not contained in the table.

For fixed block sizes the auxiliary memory is $O(b_q b_k + (b_q + b_k) d + T)$ elements plus $O((T + S) d)$ bytes for the checks. The latter are at
most a quarter of the float32 operands, but they dominate if $S d_k$ is much larger than a block: for $T = 64$, $S = 16000$, $d_k = 256$, $d_v = 1$ and blocks of
16, the forward pass needs 4.1 MB, the size of the check of the keys, and not 18 KB. If $b_q b_k$ exceeds $T d$, the blocks and not the
operands determine the peak, and nothing is gained by blocks larger than the sequences.

**Dense user masks.** An `attention_mask` of shape $(T, S)$ takes $TS$ bytes, a quarter of a float32 score matrix, before attention starts.
It is read blockwise and not copied, but it is quadratic. `BlockwiseContext.mask_nbytes` reports it separately. Causal and padding masks are
passed as `causal=True` and `key_padding_mask` and take 0 and $S$ bytes.

**Model against measurement.** Over all 83 measured configurations the ratio of measured to theoretical memory is 1.00 to 1.57 for the forward
and 1.00 to 1.24 for the backward peak. The larger deviations belong to the smallest problems. NumPy allocates
iteration buffers of up to about 100 KB for in-place operations that broadcast, a constant that the formulas omit. The size of the
saved tensors agrees exactly.

## Sequence length

$d = 64$, no mask. `saved` includes the operands. Medians of 20 ($T \le 1024$), 7 ($T \le 4096$) or 3 repetitions:

| $T$ |  | Forward, ms | Backward, ms | Forward peak, MiB | Backward peak, MiB | Saved, MiB | Tokens/s |
|---|---|---|---|---|---|---|---|
| 128 | dense | 0.11 | 0.157 | 0.111 | 0.238 | 0.156 | 479,940 |
| 128 | blocks 128 | 0.126 | 0.195 | 0.133 | 0.256 | 0.126 | 397,763 |
| 256 | dense | 0.349 | 0.491 | 0.377 | 0.757 | 0.438 | 304,653 |
| 256 | blocks 128 | 0.418 | 0.695 | 0.168 | 0.35 | 0.252 | 230,071 |
| 256 | blocks 256 | 0.377 | 0.617 | 0.385 | 0.725 | 0.252 | 257,468 |
| 512 | dense | 1.15 | 1.86 | 1.38 | 3.01 | 1.38 | 169,750 |
| 512 | blocks 128 | 1.42 | 2.4 | 0.234 | 0.538 | 0.504 | 134,292 |
| 512 | blocks 256 | 1.32 | 2.39 | 0.452 | 0.913 | 0.504 | 138,128 |
| 1024 | dense | 4.46 | 7.68 | 5.25 | 12 | 4.75 | 84,336 |
| 1024 | blocks 128 | 5.55 | 9.52 | 0.368 | 0.913 | 1.01 | 67,945 |
| 1024 | blocks 256 | 4.01 | 7.63 | 0.582 | 1.29 | 1.01 | 88,006 |
| 2048 | dense | 16 | 31.2 | 20.5 | 48 | 17.5 | 43,314 |
| 2048 | blocks 128 | 22.2 | 37.9 | 0.652 | 1.66 | 2.02 | 34,077 |
| 2048 | blocks 256 | 16.2 | 30.1 | 0.845 | 2.04 | 2.02 | 44,183 |
| 4096 | dense | 79.6 | 131 | 81 | 192 | 67 | 19,446 |
| 4096 | blocks 128 | 87.7 | 150 | 1.29 | 3.26 | 4.03 | 17,235 |
| 4096 | blocks 256 | 63.3 | 118 | 1.36 | 3.54 | 4.03 | 22,542 |
| 8192 | dense | 327 | 540 | 322 | 768 | 262 | 9,445 |
| 8192 | blocks 128 | 343 | 587 | 2.57 | 6.51 | 8.06 | 8,805 |
| 8192 | blocks 256 | 252 | 473 | 2.57 | 6.54 | 8.06 | 11,308 |
| 16384 | dense | 1,356 | 2,160 | 1,284 | 3,072 | 1,036 | 4,660 |
| 16384 | blocks 256 | 1,012 | 1,919 | 5.14 | 13 | 16.1 | 5,589 |

Causal attention. Dense attention scores all pairs and additionally needs the mask; blockwise attention skips blocks:

| $T$ |  | Forward, ms | Backward, ms | Forward peak, MiB | Backward peak, MiB | Saved, MiB | Mask, MiB | Tokens/s |
|---|---|---|---|---|---|---|---|---|
| 128 | dense | 0.113 | 0.141 | 0.127 | 0.238 | 0.156 | 0.0156 | 505,429 |
| 128 | blocks 128 | 0.131 | 0.192 | 0.179 | 0.271 | 0.126 | 0 | 396,223 |
| 256 | dense | 0.349 | 0.436 | 0.44 | 0.757 | 0.438 | 0.0625 | 325,969 |
| 256 | blocks 128 | 0.325 | 0.513 | 0.214 | 0.365 | 0.252 | 0 | 305,471 |
| 256 | blocks 256 | 0.416 | 0.58 | 0.448 | 0.787 | 0.252 | 0 | 257,196 |
| 512 | dense | 1.13 | 1.76 | 1.63 | 3.01 | 1.38 | 0.25 | 177,080 |
| 512 | blocks 128 | 0.976 | 1.61 | 0.28 | 0.553 | 0.504 | 0 | 197,997 |
| 512 | blocks 256 | 0.958 | 1.55 | 0.514 | 0.975 | 0.504 | 0 | 203,903 |
| 1024 | dense | 4.53 | 6.86 | 6.25 | 12 | 4.75 | 1 | 89,957 |
| 1024 | blocks 128 | 3.35 | 5.61 | 0.412 | 0.929 | 1.01 | 0 | 114,292 |
| 1024 | blocks 256 | 2.75 | 5.1 | 0.644 | 1.35 | 1.01 | 0 | 130,510 |
| 2048 | dense | 17.4 | 31.2 | 24.5 | 48 | 17.5 | 4 | 42,090 |
| 2048 | blocks 128 | 12.1 | 20.5 | 0.675 | 1.68 | 2.02 | 0 | 62,780 |
| 2048 | blocks 256 | 9.46 | 17.3 | 0.905 | 2.1 | 2.02 | 0 | 76,531 |
| 4096 | dense | 86.6 | 131 | 97 | 192 | 67 | 16 | 18,839 |
| 4096 | blocks 128 | 45.7 | 77.8 | 1.29 | 3.26 | 4.03 | 0 | 33,179 |
| 4096 | blocks 256 | 34.2 | 64.2 | 1.43 | 3.6 | 4.03 | 0 | 41,624 |
| 8192 | dense | 352 | 543 | 386 | 768 | 262 | 64 | 9,150 |
| 8192 | blocks 128 | 176 | 300 | 2.57 | 6.51 | 8.06 | 0 | 17,185 |
| 8192 | blocks 256 | 133 | 248 | 2.57 | 6.6 | 8.06 | 0 | 21,476 |
| 16384 | dense | 1,443 | 2,145 | 1,540 | 3,072 | 1,036 | 256 | 4,567 |
| 16384 | blocks 256 | 515 | 972 | 5.14 | 13 | 16.1 | 0 | 11,020 |

Exponents $a$ of $y \propto T^a$, fitted for $T \ge 1024$:

|  | Causal | Forward latency | Backward latency | Forward peak | Backward peak | Saved | Forward operations |
|---|---|---|---|---|---|---|---|
| dense | no | 2.08 | 2.04 | 1.98 | 2.00 | 1.94 | 2.00 |
| blocks 64 | no | 1.95 | 1.95 | 0.99 | 1.00 | 1.00 | 2.00 |
| blocks 128 | no | 1.98 | 1.98 | 0.94 | 0.95 | 1.00 | 2.00 |
| blocks 256 | no | 1.99 | 1.99 | 0.79 | 0.84 | 1.00 | 2.00 |
| blocks 512 | no | 1.98 | 2.03 | 0.38 | 0.51 | 1.00 | 2.00 |
| dense | yes | 2.10 | 2.07 | 1.99 | 2.00 | 1.94 | 2.00 |
| blocks 64 | yes | 1.94 | 1.95 | 0.97 | 0.99 | 1.00 | 1.97 |
| blocks 128 | yes | 1.91 | 1.91 | 0.89 | 0.94 | 1.00 | 1.95 |
| blocks 256 | yes | 1.89 | 1.90 | 0.75 | 0.82 | 1.00 | 1.93 |
| blocks 512 | yes | 1.79 | 1.80 | 0.34 | 0.48 | 1.00 | 1.84 |

* The memory of dense attention is quadratic, that of blockwise attention approaches exponent one from below: for large blocks and moderate $T$ the constant
  term $b_q b_k$ is still visible.
* The latency of both is quadratic. **The advantage of blockwise attention is memory, not complexity.**
* Causal block skipping halves operations and time compared with the unmasked blockwise evaluation for long sequences.
* For $d = 64$, blockwise attention with blocks of 256 breaks even with dense attention between $T \approx 1024$ and 2048 and is faster beyond, although it performs more operations. A
  plausible explanation is that one block of scores (256 KiB) fits into the L2 cache (1 MiB per core), while the dense matrices are
  streamed from main memory and newly allocated in each call. This is an interpretation; neither cache misses nor page faults were
  measured.

No configuration had to be skipped: the largest dense problem needs 4.0 GiB in total, less than the limit of 8 GiB.

## Head dimension

$T = 2048$, no mask, blocks of 256:

| $d$ |  | Forward, ms | Backward, ms | Forward peak, MiB | Backward peak, MiB | Saved, MiB | Backward peak, dense / blockwise |
|---|---|---|---|---|---|---|---|
| 32 | dense | 12.2 | 24.5 | 20.3 | 48 | 16.8 |  |
| 32 | blockwise | 11.4 | 19.5 | 0.594 | 1.29 | 1.02 | 37.3 |
| 64 | dense | 16 | 31.2 | 20.5 | 48 | 17.5 |  |
| 64 | blockwise | 16.2 | 30.1 | 0.845 | 2.04 | 2.02 | 23.6 |
| 128 | dense | 23.1 | 45.6 | 21 | 48 | 19 |  |
| 128 | blockwise | 24.2 | 49.1 | 1.41 | 3.54 | 4.02 | 13.6 |
| 256 | dense | 37.8 | 75.9 | 22 | 48 | 22 |  |
| 256 | blockwise | 40.1 | 89 | 2.53 | 6.76 | 8.02 | 7.1 |

The score matrices do not depend on $d$, so the relative memory saving shrinks as $d$ grows: the operands and gradients, which both
methods need, scale with $d$. The latency advantage disappears as well: for $d = 256$ dense attention is faster at this length.

## Numerical agreement

Largest normalised difference between blockwise and dense results in the runs above: 2.9e-7 for the output, 3.6e-7 for the gradients.
All gradients have a cosine similarity of 1 to the ten digits stored in the CSV files. Validation in all precisions is described in
[memory_efficient_backward.md](memory_efficient_backward.md#validation).

## Block sizes

Latency of forward plus backward pass in ms. Rows are query block sizes, columns key block sizes. Each value is the median of 7
repetitions, in which all configurations take turns.

$T = 512$, $d = 64$; dense: 2.87 ms, 4.14 MiB

| $b_q \backslash b_k$ | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| **16** | 65.4 | 34.6 | 19.2 | 11.8 | 7.74 | 5.64 |
| **32** | 35 | 19.1 | 11.2 | 7.15 | 5.04 | 4.54 |
| **64** | 19.7 | 11.4 | 7 | 4.86 | 4.07 | 3.55 |
| **128** | 12.2 | 7.5 | 5.04 | 4.12 | 3.48 | 3.27 |
| **256** | 8.49 | 5.63 | 4.36 | 3.53 | **3.13** | 3.57 |
| **512** | 6.32 | 4.91 | 3.71 | 3.21 | 3.53 | 3.26 |

$T = 2048$, $d = 64$; dense: 51.7 ms, 64.5 MiB

| $b_q \backslash b_k$ | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| **16** | 1,032 | 542 | 294 | 178 | 116 | 86.1 |
| **32** | 550 | 299 | 174 | 113 | 79.5 | 72.5 |
| **64** | 307 | 182 | 110 | 75.6 | 63.1 | 56.4 |
| **128** | 193 | 123 | 79.6 | 62.9 | 52.4 | 47.6 |
| **256** | 129 | 86 | 67 | 54.1 | **47.4** | 49.6 |
| **512** | 97.9 | 79.8 | 60.4 | 48.9 | 49.9 | 49.2 |

$T = 2048$, $d = 256$; dense: 117 ms, 66 MiB

| $b_q \backslash b_k$ | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| **64** | 241 | 191 | 166 | 162 |
| **128** | 196 | 166 | 148 | 139 |
| **256** | 172 | 145 | 138 | 132 |
| **512** | 167 | 148 | 133 | **131** |

$T = 4096$, $d = 64$; dense: 219 ms, 257 MiB

| $b_q \backslash b_k$ | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| **64** | 446 | 305 | 256 | 225 | 209 | 203 |
| **128** | 315 | 254 | 215 | 191 | 192 | 208 |
| **256** | 275 | 228 | 193 | **184** | 204 | 198 |
| **512** | 240 | 201 | 191 | 200 | 193 | 197 |
| **1024** | 219 | 203 | 204 | 190 | 191 | 195 |
| **2048** | 219 | 217 | 199 | 195 | 189 | 202 |

**Pareto frontier.** Configurations for which no other one is at least as good in latency and peak memory and better in one of them:

| $T$ | $d$ | $b_q \times b_k$ | Step, ms | Step peak, MiB | ns per pair |
|---|---|---|---|---|---|
| 512 | 64 | 64 × 16 | 19.7 | 0.548 | 75.0 |
| 512 | 64 | 16 × 64 | 19.2 | 0.548 | 73.2 |
| 512 | 64 | 32 × 32 | 19.1 | 0.548 | 72.8 |
| 512 | 64 | 32 × 64 | 11.2 | 0.551 | 42.9 |
| 512 | 64 | 64 × 64 | 7 | 0.566 | 26.7 |
| 512 | 64 | 128 × 64 | 5.04 | 0.609 | 19.2 |
| 512 | 64 | 64 × 128 | 4.86 | 0.609 | 18.5 |
| 512 | 64 | 128 × 128 | 4.12 | 0.67 | 15.7 |
| 512 | 64 | 64 × 256 | 4.07 | 0.67 | 15.5 |
| 512 | 64 | 128 × 256 | 3.48 | 0.794 | 13.3 |
| 512 | 64 | 128 × 512 | 3.27 | 1.04 | 12.5 |
| 512 | 64 | 256 × 256 | 3.13 | 1.04 | 12.0 |
| 512 | 64 | dense | 2.87 | 4.14 | 10.9 |
| 2048 | 64 | 16 × 128 | 178 | 2.15 | 42.5 |
| 2048 | 64 | 256 × 32 | 86 | 2.15 | 20.5 |
| 2048 | 64 | 64 × 128 | 75.6 | 2.15 | 18.0 |
| 2048 | 64 | 64 × 256 | 63.1 | 2.19 | 15.0 |
| 2048 | 64 | 128 × 128 | 62.9 | 2.19 | 15.0 |
| 2048 | 64 | 64 × 512 | 56.4 | 2.31 | 13.4 |
| 2048 | 64 | 128 × 256 | 52.4 | 2.31 | 12.5 |
| 2048 | 64 | 256 × 256 | 47.4 | 2.56 | 11.3 |
| 2048 | 256 | 256 × 64 | 172 | 8.53 | 41.0 |
| 2048 | 256 | 64 × 256 | 166 | 8.53 | 39.5 |
| 2048 | 256 | 128 × 256 | 148 | 8.53 | 35.4 |
| 2048 | 256 | 256 × 128 | 145 | 8.53 | 34.5 |
| 2048 | 256 | 256 × 256 | 138 | 8.78 | 32.9 |
| 2048 | 256 | 256 × 512 | 132 | 9.28 | 31.4 |
| 2048 | 256 | 512 × 512 | 131 | 10.1 | 31.3 |
| 2048 | 256 | dense | 117 | 66 | 28.0 |
| 4096 | 64 | 128 × 128 | 254 | 4.29 | 15.1 |
| 4096 | 64 | 64 × 512 | 225 | 4.33 | 13.4 |
| 4096 | 64 | 128 × 256 | 215 | 4.33 | 12.8 |
| 4096 | 64 | 64 × 1024 | 209 | 4.58 | 12.5 |
| 4096 | 64 | 128 × 512 | 191 | 4.58 | 11.4 |
| 4096 | 64 | 256 × 512 | 184 | 5.08 | 11.0 |

* **Latency.** Small blocks are slow because every block costs a number of Python and NumPy calls, about 63 µs per block for the whole step in the limit of
  small blocks. This overhead is a property of this implementation. A compiled kernel would have another optimum.
* **Memory.** Below a certain block size the peak does not decrease any more, because the gradients, which every method has to return, dominate.
* **Asymmetry.** Wide blocks ($b_q < b_k$) are faster than the transposed tall ones in 44 of 51 pairs; the latency ratio tall to wide lies between 0.97 and 1.14. Wide blocks need fewer rescalings of the output, one per key block.
* **Cache.** Blocks above 512 × 512 (1 MiB of scores) are not faster than smaller ones for $T = 4096$. This is consistent with a limit set by the L2 cache but
  does not prove it. Among blocks of at least 256 × 256 the latencies
  differ by 5 to 14 %, which is the size of the scatter between runs.
* **Numerical error.** Between 1.0e-7 and 3.2e-7 (largest normalised gradient difference from dense attention) without a trend that would matter for
  the choice of the block size.
* **Recomputation** of the weights takes 22 to 39 % of the backward latency.

The default of 256 is a compromise for this machine. The optimum depends on length, width, processor and mask, so the sizes are parameters and
should be measured where speed matters.

## Recomputation

Three strategies for the same function, and sliding-window attention for comparison. `store` is dense attention. `recompute` uses a single block
that covers everything: only the storage of the weights is removed. `blockwise` uses blocks of 256. Ratios refer to `store`:

| $T$ | Causal | Strategy | Saved | Step peak | Backward operations | Backward latency | Step latency | Output difference |
|---|---|---|---|---|---|---|---|---|
| 256 | no | recompute | 0.576 | 0.739 | 1.25 | 1.37 | 1.27 | 0 |
| 256 | no | blockwise | 0.576 | 0.739 | 1.25 | 1.27 | 1.20 | 0 |
| 512 | no | recompute | 0.366 | 0.615 | 1.25 | 1.22 | 1.18 | 0 |
| 512 | no | blockwise | 0.366 | 0.252 | 1.25 | 1.25 | 1.20 | 4.8e-7 |
| 1024 | no | recompute | 0.212 | 0.556 | 1.25 | 1.14 | 1.09 | 0 |
| 1024 | no | blockwise | 0.212 | 0.095 | 1.25 | 1.06 | 1.03 | 4.9e-7 |
| 2048 | no | recompute | 0.115 | 0.528 | 1.25 | 1.03 | 1.05 | 0 |
| 2048 | no | blockwise | 0.115 | 0.040 | 1.25 | 0.91 | 0.94 | 5.3e-7 |
| 4096 | no | recompute | 0.060 | 0.514 | 1.25 | 1.04 | 0.98 | 0 |
| 4096 | no | blockwise | 0.060 | 0.018 | 1.25 | 0.99 | 0.92 | 5.1e-7 |
| 8192 | no | recompute | 0.031 | 0.507 | 1.25 | 1.01 | 0.99 | 0 |
| 8192 | no | blockwise | 0.031 | 0.008 | 1.25 | 0.96 | 0.94 | 5.3e-7 |
| 256 | yes | recompute | 0.576 | 0.797 | 1.25 | 1.34 | 1.24 | 0 |
| 256 | yes | blockwise | 0.576 | 0.797 | 1.25 | 1.16 | 1.04 | 0 |
| 256 | yes | sliding window | 0.714 | 1.123 | 0.50 | 2.06 | 1.75 | 2.9e-1 |
| 512 | yes | recompute | 0.366 | 0.676 | 1.25 | 1.30 | 1.26 | 0 |
| 512 | yes | blockwise | 0.366 | 0.267 | 0.94 | 0.93 | 0.89 | 1.6e-7 |
| 512 | yes | sliding window | 0.455 | 0.548 | 0.25 | 0.93 | 0.83 | 5.7e-1 |
| 1024 | yes | recompute | 0.212 | 0.618 | 1.25 | 1.30 | 1.23 | 0 |
| 1024 | yes | blockwise | 0.212 | 0.099 | 0.78 | 0.74 | 0.69 | 2.3e-7 |
| 1024 | yes | sliding window | 0.263 | 0.270 | 0.12 | 0.45 | 0.40 | 9.3e-1 |
| 2048 | yes | recompute | 0.115 | 0.590 | 1.25 | 1.14 | 1.12 | 0 |
| 2048 | yes | blockwise | 0.115 | 0.041 | 0.70 | 0.53 | 0.52 | 2.7e-7 |
| 2048 | yes | sliding window | 0.143 | 0.134 | 0.06 | 0.19 | 0.17 | 1.3 |
| 4096 | yes | recompute | 0.060 | 0.576 | 1.25 | 1.11 | 1.07 | 0 |
| 4096 | yes | blockwise | 0.060 | 0.018 | 0.66 | 0.48 | 0.44 | 3.0e-7 |
| 4096 | yes | sliding window | 0.075 | 0.067 | 0.03 | 0.10 | 0.08 | 2.0 |
| 8192 | yes | recompute | 0.031 | 0.569 | 1.25 | 1.03 | 1.01 | 0 |
| 8192 | yes | blockwise | 0.031 | 0.008 | 0.64 | 0.44 | 0.42 | 3.2e-7 |
| 8192 | yes | sliding window | 0.038 | 0.033 | 0.02 | 0.04 | 0.04 | 2.7 |

* Saving statistics instead of weights reduces the context from $O(TS)$ to $O(T d)$. This alone halves the step peak at best, because the backward pass still
  creates complete matrices. The large reduction requires recomputation **and** tiling.
* The operations of the backward pass increase by 25 %. The measured overhead of `recompute` is smaller for most lengths, 1 % to 37 % without a mask.
  Matrix products, which make up most of the additional operations, are fast compared with the elementwise steps.
* Recomputation is worthwhile if memory limits the length or batch size, or if tiling makes the step faster. For short sequences ($T < 1024$ without a mask) dense
  attention is faster and its memory is small, so storing the weights is the better choice.
* A dense implementation could use less memory than this one: its backward pass returns the gradients of scores and weights and needs three arrays of
  $TS$ elements at its peak. One array could be avoided by working in place. The quadratic growth would remain.

### Sliding window is not a memory-efficient evaluation of the same function

| | Blockwise | Sliding window |
|---|---|---|
| Function | equal to dense attention | a different one: each query sees at most $W$ keys |
| Output difference from dense attention, causal, $T = 4096$ | 3.0e-7 (rounding) | 2.00 |
| Operations | $O(T S d)$ | $O(T W d)$ |
| Additional memory for fixed $d$ | $O(b_q b_k + T + S)$ | $O(T W)$ |

The difference is the relative Frobenius norm for random inputs. Blockwise attention changes the *order* of the computation, a sliding window changes the
*context*. The second saves time as well, at the price of information that lies outside of the window.

## Training

The key-value retrieval task of [learning_experiment.md](learning_experiment.md) was trained with both implementations: same data,
initial weights, batches, loss, optimiser, learning rate (1.0) and 3000 steps, five seeds, float64, blocks of 4 × 4 for the 9 tokens.

| Model | Training loss, dense | Training loss, blockwise | Validation accuracy, dense | Validation accuracy, blockwise | Largest loss difference | Largest gradient error |
|---|---|---|---|---|---|---|
| multi-head | 3.646e-04 | 3.646e-04 | 100.00 % | 100.00 % | 4.4e-16 | 3.2e-14 |
| grouped-query | 2.604e-04 | 2.604e-04 | 99.99 % | 99.99 % | 4.4e-16 | 3.0e-14 |
| multi-query | 1.775e-04 | 1.775e-04 | 100.00 % | 100.00 % | 8.9e-16 | 2.9e-14 |

Over all 15 pairs of runs the losses differ by at most 8.9e-16 at every evaluation and all accuracies are identical. At equal weights and batch, the normalised error of
the parameter gradients is at most 3.2e-14. It increases during training together with the saturation of the weights, as expected from the
[error analysis](memory_efficient_backward.md#accuracy-for-saturated-weights).

One training step (four heads, $d_{head} = 8$, float64), median of 20 repetitions:

| Model | Batch | $T$ | Block | Latency, dense, ms | Latency, blockwise, ms | Peak, dense, MiB | Peak, blockwise, MiB |
|---|---|---|---|---|---|---|---|
| multi-head | 64 | 9 | 4 | 1.72 | 2.84 | 2.59 | 2.15 |
| grouped-query | 64 | 9 | 4 | 1.66 | 2.9 | 2.16 | 1.72 |
| multi-query | 64 | 9 | 4 | 1.45 | 2.6 | 1.88 | 1.44 |
| multi-head | 4 | 128 | 64 | 4.91 | 5.07 | 8.86 | 2.31 |
| grouped-query | 4 | 128 | 64 | 4.83 | 4.98 | 8.73 | 2.06 |
| multi-query | 4 | 128 | 64 | 4.75 | 4.9 | 8.67 | 1.93 |
| multi-head | 4 | 512 | 64 | 112 | 56.4 | 131 | 7.54 |
| grouped-query | 4 | 512 | 64 | 108 | 62.5 | 131 | 6.03 |
| multi-query | 4 | 512 | 64 | 106 | 52.9 | 131 | 5.03 |
| multi-head | 4 | 1024 | 64 | 683 | 397 | 519 | 15 |
| grouped-query | 4 | 1024 | 64 | 690 | 458 | 518 | 12 |
| multi-query | 4 | 1024 | 64 | 705 | 394 | 517 | 10 |

For the 9 tokens of the task, blockwise attention is *slower* and saves little memory. The experiment demonstrates equivalence, not an advantage. The
longer random sequences show where the advantage begins.

## Limitations

* One processor, one BLAS thread, one BLAS library. Ratios of latencies will differ elsewhere.
* `tracemalloc` covers arrays of NumPy, not the packing buffers of BLAS.
* The time per block is dominated by interpreter overhead for small blocks. The results do not predict the behaviour of GPU kernels, and no transfer between
  memory levels was measured.
* Timings are medians of few repetitions for long sequences. Differences below about 10 % should not be interpreted.

Reproduce with

```
python -m experiments.online_softmax_analysis
python -m experiments.blockwise_validation        # about 30 seconds
python -m experiments.blockwise_memory_scaling    # about 2 minutes, up to 5 GiB of memory
python -m experiments.block_size_analysis         # about 3 minutes
python -m experiments.recomputation_analysis      # about 1 minute
python -m experiments.blockwise_learning          # about 2 minutes
```
