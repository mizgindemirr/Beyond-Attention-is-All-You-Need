# Attention From Scratch

## Project Overview

A reference implementation of attention mechanisms in Python and NumPy. It aims at
mathematical correctness, defined numerical behaviour and reproducible validation rather than
speed. No deep-learning framework is required; PyTorch is used only by optional tests.

The project covers the forward computation of single-head, multi-head, multi-query, grouped-query
and sliding-window attention, tools for analysing attention weights, and benchmarks of this
implementation. Backpropagation, online softmax, blockwise attention and key/value caching are not
implemented.

## Implemented Attention Mechanisms

| Component | Interface |
|---|---|
| Numerically stable, masked softmax | `softmax` |
| Scaled dot-product attention | `scaled_dot_product_attention`, `dot_product_scores` |
| Query, key and value projections | `LinearProjection`, `QKVProjection` |
| Self-attention | `SelfAttention` |
| Causal attention | `SelfAttention(..., causal=True)`, `causal_mask` |
| Cross-attention | `CrossAttention` |
| Multi-head self-, causal and cross-attention | `MultiHeadAttention` |
| Multi-query attention | `MultiQueryAttention` |
| Grouped-query attention | `GroupedQueryAttention`, `kv_head_assignment` |
| Sliding-window attention, local and dense reference | `SlidingWindowAttention`, `sliding_window_attention`, `sliding_window_attention_dense` |
| Head statistics | `attention.analysis` |
| Padding and combined masks | `padding_mask`, `expand_key_padding_mask`, `expand_query_padding_mask`, `combine_masks` |

## Mathematical Formulation

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

with $Q = X W_Q$, $K = Y W_K$, $V = Y W_V$, and $Y = X$ for self-attention. Multi-head
attention evaluates $h$ such heads with separate projections and combines them linearly:

$$
\mathrm{MultiHead}(X, Y) = [H_1; \ldots; H_h] \, W_O, \qquad
H_i = \mathrm{Attention}(X W_Q^{(i)}, Y W_K^{(i)}, Y W_V^{(i)})
$$

For query length $T$ and key length $S$, one head takes $O(TS(d_k + d_v))$ time and $O(TS)$
memory per sequence.

Grouped-query attention lets query head $i$ use the key/value head $\lfloor i g / h \rfloor$ of $g$
heads. Multi-head ($g = h$) and multi-query attention ($g = 1$) are its limiting cases. Sharing
reduces parameters and key/value tensors, but not the $h$ score matrices. Sliding-window attention
restricts each query to $W$ neighbouring keys, which reduces time and memory to $O(TW)$. Details are
given in [docs/attention_architectures.md](docs/attention_architectures.md).

Shapes, cost and memory of the basic operations are listed in
[docs/mathematical_foundations.md](docs/mathematical_foundations.md).

Masks are boolean. `True` means that the query **may** attend to the key. Masks are combined by
logical AND. A query without any admissible key receives zero weights and a zero output.

## Installation

Python 3.10 or later and NumPy 1.26 or later are required.

```
python -m pip install -e .              # library only
python -m pip install -e ".[test]"      # with pytest
python -m pip install -e ".[reference]" # with pytest and PyTorch
```

## Usage

```python
import numpy as np
from attention import (
    GroupedQueryAttention,
    MultiHeadAttention,
    SelfAttention,
    SlidingWindowAttention,
    padding_mask,
    scaled_dot_product_attention,
)
from attention.analysis import head_redundancy

rng = np.random.default_rng(0)

# Functional interface: (..., T, d_k), (..., S, d_k), (..., S, d_v)
query, key, value = rng.normal(size=(5, 8)), rng.normal(size=(7, 8)), rng.normal(size=(7, 4))
output, weights = scaled_dot_product_attention(query, key, value)  # (5, 4), (5, 7)

# Causal self-attention on a padded batch
layer = SelfAttention.initialize(d_model=16, d_k=8, d_v=8, rng=rng, causal=True)
x = rng.normal(size=(2, 6, 16)).astype(np.float32)
output, weights = layer(x, key_padding_mask=padding_mask([6, 4]))  # (2, 6, 8), (2, 6, 6)

# Multi-head attention; d_k = d_v = d_model / num_heads unless given
layer = MultiHeadAttention.initialize(d_model=16, num_heads=4, rng=rng)
output, weights = layer(x)  # self-attention: (2, 6, 16), (2, 4, 6, 6)
source = rng.normal(size=(2, 9, 16)).astype(np.float32)
output, weights = layer(x, source)  # cross-attention: (2, 6, 16), (2, 4, 6, 9)

# Four query heads sharing two key/value heads
grouped = GroupedQueryAttention.initialize(d_model=16, num_heads=4, num_kv_heads=2, rng=rng)
output, weights = grouped(x)  # (2, 6, 16), (2, 4, 6, 6)
redundancy = head_redundancy(weights)

# Window of three tokens; the weights are returned as a band
causal = MultiHeadAttention.initialize(d_model=16, num_heads=4, rng=rng, causal=True)
output, weights = SlidingWindowAttention(causal, window_size=3)(x)  # (2, 6, 16), (2, 4, 6, 3)
```

A complete script is in [examples/basic_attention.py](examples/basic_attention.py).

## Numerical Stability

* Softmax subtracts the maximum over the unmasked entries and neither overflows nor divides by
  zero.
* float16 inputs are accumulated in float32 and rounded once. float32 and float64 are processed
  in their own precision. Operands of different dtypes are rejected.
* NaN and infinite inputs raise `ValueError`. Overflow caused by finite inputs raises
  `FloatingPointError`. Neither is propagated silently.

The full contract, the error analysis and measured errors are in
[docs/numerical_stability.md](docs/numerical_stability.md).

## Validation

```
python -m pytest
python -m pytest tests/test_reference.py -rP   # prints the differences from PyTorch
```

The tests compare against values derived by hand, a 50-digit evaluation of softmax, a scalar
loop evaluation of attention and, if installed, PyTorch. They also check normalisation, masking,
causality, permutation properties, batching, determinism and invalid inputs. NumPy runtime
warnings are treated as failures.

Largest absolute differences from PyTorch 2.16.0 on CPU:

| Comparison | float32 | float64 |
|---|---|---|
| Softmax | 1.2e-07 | 2.2e-16 |
| Scaled attention | 6.0e-07 | 1.0e-15 |
| Unscaled attention | 3.3e-06 | 8.5e-15 |
| Causal self-attention with padding | 4.8e-07 | 6.7e-16 |
| Cross-attention | 2.4e-07 | 6.7e-16 |
| Multi-head causal self-attention with padding | 9.5e-07 | 1.8e-15 |
| Multi-head cross-attention | 9.5e-07 | 2.7e-15 |
| Grouped-query attention, 1 to 8 key/value heads | 7.2e-07 | 1.3e-15 |
| Local sliding-window attention | 5.4e-07 | 1.8e-15 |

The multi-head rows compare against `torch.nn.MultiheadAttention` with identical parameters, the
grouped-query row against `scaled_dot_product_attention` with `enable_gqa`, and the sliding-window row
against PyTorch multi-head attention with a banded mask. Grouped-query attention is also tested to
equal multi-head and multi-query attention in its limiting cases, and all variants are compared with
loop-based references that replicate key/value heads explicitly.

## Experimental Analysis

`experiments/scaling_analysis.py` compares scaled and unscaled attention on identical standard
normal queries and keys (64 keys, 256 queries, 30 replicates, seed 0). Means over replicates:

| $d_k$ | Variance, unscaled | Entropy, scaled | Entropy, unscaled | Saturated, unscaled | Mean Jacobian norm, scaled | Mean, unscaled | Median, unscaled |
|---|---|---|---|---|---|---|---|
| 16 | 16.0 | 3.69 | 1.37 | 2.0 % | 0.183 | 0.293 | 0.327 |
| 64 | 63.9 | 3.69 | 0.58 | 19.4 % | 0.183 | 0.214 | 0.207 |
| 256 | 255.9 | 3.69 | 0.26 | 47.5 % | 0.183 | 0.122 | 0.025 |
| 1024 | 1026 | 3.69 | 0.13 | 70.2 % | 0.184 | 0.069 | 0.0004 |

Unscaled scores have variance $d_k$, and the attention weights collapse onto few keys as $d_k$
grows. With scaling, all metrics are independent of $d_k$ within the statistical scatter. The
unscaled Jacobian norm decays slowly in the mean, approaching $d_k^{-1/2}$, but rapidly in the
median, and for $d_k \le 64$ its mean exceeds that of scaled attention. Standard deviations,
assumptions, theory and limitations are discussed in
[docs/mathematical_foundations.md](docs/mathematical_foundations.md#scaling-experiment).

The architectures were compared on one CPU thread (AMD Ryzen 9 7900, NumPy 2.5.4). For $d = 512$, eight
query heads, float32 and batch size one:

| Mechanism | KV heads | Parameters | KV tensors, $T = 2048$ | Peak memory, $T = 2048$ | Latency, $T = 64$ | Latency, $T = 2048$ |
|---|---|---|---|---|---|---|
| Multi-head | 8 | 1,048,576 | 8 MiB | 176 MiB | 1.34 ms | 202 ms |
| Grouped-query | 2 | 655,360 | 2 MiB | 170 MiB | 0.93 ms | 189 ms |
| Multi-query | 1 | 589,824 | 1 MiB | 169 MiB | 0.85 ms | 187 ms |

The score matrices dominate long sequences and are not reduced by sharing key/value heads. For
$d = 256$, four heads and $T = 4096$, the local sliding window with $w = 64$ takes 31 ms and 29 MiB
against 382 ms and 368 MiB for full attention, and scales linearly with $T$. These figures describe
this NumPy implementation, not optimised kernels. See
[docs/computational_complexity.md](docs/computational_complexity.md),
[docs/benchmark_methodology.md](docs/benchmark_methodology.md) and
[docs/head_analysis.md](docs/head_analysis.md).

From the repository root:

```
python experiments/scaling_analysis.py   # writes experiments/results/scaling_analysis*.csv
python experiments/numerical_error.py    # writes experiments/results/numerical_error.csv
python -m experiments.architecture_comparison grid     # about 6 minutes, up to 15 GiB of memory
python -m experiments.architecture_comparison latency  # about 7 minutes
python -m experiments.sliding_window_analysis          # about 3 minutes
python -m experiments.head_analysis
```

## References

* A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser,
  I. Polosukhin. Attention Is All You Need. Advances in Neural Information Processing Systems
  30, 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
* N. Shazeer. Fast Transformer Decoding: One Write-Head is All You Need. 2019.
  [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
* J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebron, S. Sanghai. GQA: Training
  Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. 2023.
  [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
* I. Beltagy, M. E. Peters, A. Cohan. Longformer: The Long-Document Transformer. 2020.
  [arXiv:2004.05150](https://arxiv.org/abs/2004.05150)

Released under the [MIT License](LICENSE).
