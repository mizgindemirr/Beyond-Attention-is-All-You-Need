# Computational Complexity

Theoretical cost of the attention mechanisms, followed by measurements of this implementation.
The two are kept apart: formulas come from `benchmarks/complexity.py`, measurements from the
files in `experiments/results/`. Measurement procedures are described in
[benchmark_methodology.md](benchmark_methodology.md).

## Theory

Self-attention without biases, $d_k = d_v = d / h$, batch size $B$, length $T$, $h$ query heads,
$g$ KV heads. A product of $(m, n)$ and $(n, p)$ matrices counts as $2mnp$ operations. Softmax
counts as five operations per score.

| Quantity | Value | Depends on $g$ |
|---|---|---|
| Parameters | $P = 2 d^2 (1 + g/h)$ | yes |
| KV tensor elements | $2 B T d \, g/h$ | yes |
| Score elements | $B h T^2$ | **no** |
| Projection operations | $2 B T P$ | yes |
| Score and output products | $4 B T^2 d$ | **no** |
| Softmax operations | $5 B h T^2$ | **no** |

Sharing KV heads therefore reduces costs that are linear in $T$. Costs that are quadratic in $T$
stay the same, so the relative advantage in a full forward pass vanishes for long sequences.

For $d = 512$, $h = 8$, $T = 512$, $B = 1$, float32:

| | $g$ | Parameters | Parameter memory | KV tensors | Scores | Operations |
|---|---|---|---|---|---|---|
| MHA | 8 | 1,048,576 | 4.00 MiB | 2.00 MiB | 8 MiB | 1.62 G |
| GQA | 4 | 786,432 | 3.00 MiB | 1.00 MiB | 8 MiB | 1.35 G |
| GQA | 2 | 655,360 | 2.50 MiB | 0.50 MiB | 8 MiB | 1.22 G |
| MQA | 1 | 589,824 | 2.25 MiB | 0.25 MiB | 8 MiB | 1.15 G |

### Sliding window

With band width $W$ the score elements are $B h T W$ and the products cost $4 B T W d$. Both are
linear in $T$. The projections do not depend on $W$. The fraction of query-key pairs inside the
window is about $W / T$.

### Blockwise evaluation

All formulas above describe dense evaluation, where scores and weights exist as complete arrays. Blockwise evaluation needs
$O(b_q b_k + (b_q + b_k) d + T)$ elements and boolean arrays of $O((T + S) d)$ bytes for the finiteness checks, instead of $O(TS)$ memory, for the
same function. It does **not** reduce the quadratic number of operations.
Formulas for both, separated by tensor, and measurements are in [memory_scaling_analysis.md](memory_scaling_analysis.md).

### Autoregressive decoding

Theory only; measurements are in [cache_benchmark_results.md](cache_benchmark_results.md) and all formulas in
[inference_complexity.md](inference_complexity.md). With a cache, the step that attends to $t$ stored tokens projects one
token and computes $h t$ scores:

$$
\text{cache elements} = 2 B t d \, g / h, \qquad
\text{operations per step} = 2 B P + B h t \,(4 d / h + 5).
$$

For $d = 512$, $h = 8$, $t = 2048$, $B = 1$, float32 and one layer:

| $g$ | Cache | Operations per step |
|---|---|---|
| 8 | 8 MiB | 6.37 M |
| 4 | 4 MiB | 5.85 M |
| 2 | 2 MiB | 5.59 M |
| 1 | 1 MiB | 5.46 M |

The cache shrinks by $h/g$, while the operation count changes by only 14 % here. Every step reads
the entire cache. The motivation for MQA given by Shazeer (2019) is this memory traffic, not the
number of arithmetic operations. `decoding_theory.csv` lists all configurations.

## Measurements

AMD Ryzen 9 7900, Windows 11, Python 3.12.10, NumPy 2.5.4, OpenBLAS 0.3.34, **one BLAS thread**.

### Memory of MHA, GQA and MQA

The measured size of the key and value tensors equals the formula in all 2592 cells of the
architecture grid. Peak memory for $d = 512$, $h = 8$, $B = 1$, float32, in MiB:

| $g$ | KV tensors, $T = 512$ | Theoretical bound | Measured peak | KV tensors, $T = 2048$ | Theoretical bound | Measured peak |
|---|---|---|---|---|---|---|
| 8 | 2.00 | 12.00 | 14.25 | 8 | 144 | 176 |
| 4 | 1.00 | 11.00 | 13.25 | 4 | 140 | 172 |
| 2 | 0.50 | 10.50 | 12.75 | 2 | 138 | 170 |
| 1 | 0.25 | 10.25 | 12.25 | 1 | 137 | 169 |

At $T = 2048$, MQA stores one eighth of the KV data, but its peak is only 4 % lower than that of
MHA: the scores dominate and are the same.

The theoretical bound counts the tensors that must coexist when the output is computed. The
measured peak exceeds it in every cell. At $T = 2048$ the ratio is 1.18 to 1.25 for float32 and
1.11 to 1.16 for float64, mostly because of one byte per score for the finiteness check. For
float16 it is 1.60 to 1.75, because the rounded weights coexist with the float32 scores. For
short sequences and float16 it reaches 6.7, because widening the $d \times d$ weight matrices to
float32 outweighs the attention tensors. float16 thus halves the stored KV tensors, but not the
working memory.

### Latency of MHA, GQA and MQA

Median of 20 runs with standard deviation in milliseconds, $d = 512$, $h = 8$, $B = 1$, float32:

| $g$ | $T = 64$ | $T = 512$ | $T = 2048$ |
|---|---|---|---|
| 8 | 1.34 ± 0.02 | 17.08 ± 0.53 | 202.0 ± 3.9 |
| 4 | 1.07 ± 0.01 | 14.95 ± 0.23 | 193.7 ± 3.8 |
| 2 | 0.93 ± 0.01 | 13.93 ± 0.10 | 189.3 ± 3.4 |
| 1 | 0.85 ± 0.03 | 13.45 ± 0.09 | 187.2 ± 3.2 |

Latency of MQA relative to MHA over all twelve combinations of $d$ and $h$, float32, $B = 1$:

| $T$ | Measured, median (range) | Operations, median (range) |
|---|---|---|
| 64 | 0.70 (0.59 to 0.87) | 0.62 (0.55 to 0.70) |
| 128 | 0.69 (0.61 to 0.91) | 0.65 (0.57 to 0.75) |
| 256 | 0.78 (0.66 to 1.01) | 0.70 (0.60 to 0.82) |
| 512 | 0.84 (0.73 to 0.98) | 0.76 (0.65 to 0.88) |
| 1024 | 0.91 (0.81 to 0.99) | 0.83 (0.72 to 0.93) |
| 2048 | 0.96 (0.88 to 0.99) | 0.89 (0.80 to 0.96) |

The advantage shrinks with $T$, as predicted. It is smaller than the operation count suggests,
because the unchanged softmax is far more expensive per counted operation than a matrix product.

Batch size and dtype at $d = 512$, $h = 8$, $T = 512$, median in milliseconds and throughput in
tokens per second:

| Setting | MHA | MQA |
|---|---|---|
| float32, $B = 1$ | 17.1 (30.0 k) | 13.4 (38.1 k) |
| float32, $B = 4$ | 74.7 (27.4 k) | 59.2 (34.6 k) |
| float32, $B = 8$ | 152.6 (26.9 k) | 122.2 (33.5 k) |
| float16, $B = 1$ | 35.1 (14.6 k) | 28.3 (18.1 k) |
| float64, $B = 1$ | 35.5 (14.4 k) | 28.1 (18.2 k) |

Batching does not increase throughput, because one thread already processes the examples one after
another. float16 is slower than float32: it is converted to float32 and back in software.

Over all 336 timed cells the coefficient of variation has a median of 2.4 % and a maximum of
13.4 %; five cells exceed 10 %. Differences of a few percent between single cells are not
significant.

### Numerical error of MHA, GQA and MQA

Median and maximum over the grid of the largest absolute output error:

| | float16 | float32 | float64 |
|---|---|---|---|
| MHA | 3.4e-04 (8.3e-04) | 5.2e-07 (1.3e-06) | 9.4e-16 (2.7e-15) |
| GQA | 6.5e-04 (1.7e-03) | 9.8e-07 (2.4e-06) | 1.6e-15 (4.9e-15) |
| MQA | 8.2e-04 (2.2e-03) | 1.3e-06 (2.8e-06) | 2.2e-15 (5.3e-15) |

The larger errors of GQA and MQA should not be attributed to KV sharing. Glorot initialisation
gives their narrower $W_K$ and $W_V$ a larger variance, $2 / (1 + g/h)$ per output element
instead of one, which enlarges scores, outputs and hence absolute errors. See
[head_analysis.md](head_analysis.md) for the same effect in the weights.

### Sliding window

$d = 256$, $h = 4$, $B = 1$, float32, causal window. Median latency in milliseconds and measured
peak memory in MiB:

| $T$ | Full | Dense masked, $w = 64$ | Local, $w = 16$ | Local, $w = 64$ | Local, $w = 256$ |
|---|---|---|---|---|---|
| 128 | 1.09 / 1.05 | 1.08 / 1.03 | 0.98 / 0.85 | 1.15 / 1.05 | 1.97 / 1.91 |
| 512 | 6.70 / 7.50 | 6.86 / 7.50 | 3.20 / 3.30 | 3.92 / 3.79 | 6.20 / 6.13 |
| 1024 | 22.5 / 26.0 | 23.5 / 26.0 | 6.47 / 6.56 | 7.80 / 7.45 | 13.0 / 11.8 |
| 2048 | 98.0 / 96.0 | 99.5 / 96.0 | 12.3 / 13.1 | 14.9 / 14.8 | 25.2 / 23.0 |
| 4096 | 382 / 368 | 392 / 368 | 25.4 / 26.1 | 30.8 / 29.4 | 51.1 / 45.5 |

Exponent $a$ of a fit $\text{cost} \propto T^a$ over $T \ge 512$, range over all windows and both
window types:

| | Latency | Peak memory | Counted operations |
|---|---|---|---|
| Full | 1.94 to 1.96 | 1.86 to 1.87 | 1.73 |
| Dense masked | 1.95 to 1.98 | 1.87 | 1.73 |
| Local | 0.99 to 1.04 | 0.96 to 1.00 | 1.00 |

* **Length.** The local implementation scales linearly in time and memory; full and dense masked
  attention approach quadratic scaling. At $T = 4096$ and $w = 64$ the local implementation is
  12.4 times faster than full attention and needs 12.5 times less memory.
* **Window.** At $T = 4096$ latency grows by about 0.11 ms per additional key in the window, on
  top of about 24 ms for the projections and other work that does not depend on $w$. A power-law
  fit gives an exponent of only 0.25 because of this constant part, although the windowed part is
  linear in $w$.
* **Dense masking saves nothing.** It has the cost of full attention for every window. Sparsity
  of the mask, 98.4 % at $T = 4096$ and $w = 64$, does not reduce work by itself.
* **Break-even.** If the window is comparable to the sequence, the local implementation is slower:
  1.97 ms against 1.09 ms for $T = 128$, $w = 256$.

**Implementation error and context difference.** The local and the dense implementation compute the
same function and differ by at most 1.4e-06 in float32, which is rounding. Windowed and full
attention are *different functions*. The relative Frobenius norm of their difference at
$T = 4096$, causal, is

| $w$ | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| Difference relative to full attention | 3.93 | 2.87 | 2.06 | 1.44 | 0.98 |

This is the effect of removing context, not a numerical error. Values above one are expected here:
the inputs are independent random tokens, so averaging over many of them drives the output of full
attention towards zero, whereas a short window averages fewer tokens and yields larger outputs. The
numbers do not indicate how well a trained model would tolerate a window.

### Backward pass

Each matrix product $AB$ of the forward pass has two gradients, $G B^\top$ and $A^\top G$, of the same cost. Projections and attention
therefore take twice the operations of the forward pass, and the softmax derivative about as many as softmax itself. Sharing KV heads or
restricting the window changes forward and backward cost in the same proportion.

The context stores queries, keys, values, head outputs and weights: $2Td + 2Tg d_{head}$ elements plus $hTS$ weights ($hTW$ for the local window),
per sequence. Inputs and parameters are referenced.

$d = 256$, $h = 8$, float32, batch size one, one BLAS thread, median of 30 runs; sliding window causal with $w = 32$
(`experiments/backward_cost.py`):

| $T$ | Mechanism | Forward, ms | Backward, ms | Ratio | Ratio of operations | Context, MiB | Peak forward, MiB | Peak backward, MiB |
|---|---|---|---|---|---|---|---|---|
| 64 | multi-head | 0.463 | 1.05 | 2.27 | 2.00 | 0.375 | 0.519 | 1.88 |
| 64 | grouped-query (g=2) | 0.362 | 0.807 | 2.23 | 1.99 | 0.281 | 0.426 | 1.32 |
| 64 | multi-query | 0.337 | 0.666 | 1.98 | 1.99 | 0.266 | 0.41 | 1.21 |
| 64 | sliding-window (local) | 0.597 | 1.32 | 2.21 | 2.00 | 0.312 | 0.525 | 1.76 |
| 256 | multi-head | 2.74 | 5.15 | 1.88 | 1.99 | 3 | 3.57 | 7.51 |
| 256 | grouped-query (g=2) | 2.19 | 4.08 | 1.86 | 1.98 | 2.62 | 3.19 | 6.53 |
| 256 | multi-query | 2.09 | 3.87 | 1.85 | 1.98 | 2.56 | 3.13 | 6.53 |
| 256 | sliding-window (local) | 1.83 | 3.63 | 1.98 | 2.00 | 1.25 | 1.89 | 4.01 |
| 1024 | multi-head | 34.8 | 62.2 | 1.79 | 1.97 | 36 | 44 | 97.3 |
| 1024 | grouped-query (g=2) | 32.9 | 58.9 | 1.79 | 1.97 | 34.5 | 42.5 | 97.3 |
| 1024 | multi-query | 32.9 | 58.5 | 1.78 | 1.97 | 34.2 | 42.3 | 97.3 |
| 1024 | sliding-window (local) | 7.05 | 15.4 | 2.19 | 2.00 | 5 | 7.35 | 13 |

* The backward pass takes 1.78 to 2.27 times as long as the forward pass, close to the ratio of operations. The softmax derivative needs no
  exponential, which is the most likely reason for ratios below two at $T = 1024$.
* The peak of the full mechanisms at $T = 1024$ is about three weight arrays of 32 MiB: $\bar P$, $\bar Z$ and a temporary of the softmax derivative.
  Together with the context, a training step holds about 130 MiB, three times the peak of inference.
* The local window needs 13 MiB instead of 97 MiB and scales linearly in $T$.
* Keeping the context costs no measurable time.
