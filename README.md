# Attention From Scratch

## Project Overview

A reference implementation of attention mechanisms in Python and NumPy. It aims at
mathematical correctness, defined numerical behaviour and reproducible validation rather than
speed. No deep-learning framework is required; PyTorch is used only by optional tests.

The project covers the forward and the manually derived backward computation of single-head,
multi-head, multi-query, grouped-query and sliding-window attention, a blockwise evaluation with linear
memory, key/value caches with incremental decoding, tools for analysing attention weights and gradients, and benchmarks of this
implementation. There is no automatic differentiation, no Transformer model and no GPU kernel.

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
| Online softmax with streaming, merging and masks | `online_softmax_init`, `online_softmax_update`, `online_softmax_merge`, `online_softmax_normalize` |
| Blockwise attention for all layers with full context | `blockwise_attention`, `BlockwiseAttention` |
| Prefill and incremental decoding of all causal layers | `CachedAttention` |
| Key/value cache with fixed or growing capacity | `KVCache` |
| Ring-buffer cache for sliding-window attention | `SlidingKVCache` |
| Backward passes of all full-sequence mechanisms above | `attention.backward`: `*_forward`, `*_backward` |
| Softmax derivative as VJP, JVP and explicit Jacobian | `softmax_backward`, `softmax_jvp`, `softmax_jacobian` |
| Numerical gradients and error measures | `numerical_gradient`, `compare_gradients` |
| Head and gradient statistics | `attention.analysis` |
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

For query length $T$ and key length $S$, one head takes $O(TS(d_k + d_v))$ time. The dense implementation creates the scores and
weights and needs $O(TS)$ memory per sequence. The [blockwise implementation](docs/blockwise_attention.md) computes the same function
in blocks of $b_q \times b_k$ pairs with $O(b_q b_k + (b_q + b_k) d + T)$ memory in addition to inputs and output. Its time is still quadratic.

Grouped-query attention lets query head $i$ use the key/value head $\lfloor i g / h \rfloor$ of $g$
heads. Multi-head ($g = h$) and multi-query attention ($g = 1$) are its limiting cases. Sharing
reduces parameters and key/value tensors, but not the $h$ score matrices. Sliding-window attention
restricts each query to $W$ neighbouring keys, which reduces time and memory to $O(TW)$. Details are
given in [docs/attention_architectures.md](docs/attention_architectures.md).

**Decoding.** In causal self-attention, the keys and values of past tokens do not depend on later ones. A cache stores them, so a new token needs only its own projections:

$$
y_t = \mathrm{softmax}\!\left(\frac{q_t K_{\le t}^\top}{\sqrt{d_k}}\right) V_{\le t}, \qquad
\text{cache size} = N_\text{layers} \, B \, L \, g \, (d_k + d_v) \ \text{numbers}.
$$

This is the same function as one evaluation of the whole sequence, for any division into chunks. A step still takes $O(L)$ time, since the new query is compared with all $L$ keys. See
[docs/kv_cache.md](docs/kv_cache.md), [docs/autoregressive_decoding.md](docs/autoregressive_decoding.md) and [docs/inference_complexity.md](docs/inference_complexity.md).

For a loss gradient $G = \partial L / \partial Y$ with respect to the output $Y = PV$, the backward pass is

$$
\bar V = P^\top G, \quad \bar P = G V^\top, \quad
\bar Z_t = P_t \odot (\bar P_t - \langle P_t, \bar P_t \rangle), \quad
\bar Q = \tfrac{1}{\sqrt{d_k}} \bar Z K, \quad \bar K = \tfrac{1}{\sqrt{d_k}} \bar Z^\top Q .
$$

The gradient of a shared key/value head is the sum over the query heads that use it. All derivations are in
[docs/backward_derivations.md](docs/backward_derivations.md).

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
    BlockwiseAttention,
    CachedAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    SelfAttention,
    SlidingWindowAttention,
    padding_mask,
    scaled_dot_product_attention,
)
from attention.analysis import head_redundancy
from attention.backward import (
    blockwise_layer_backward,
    blockwise_layer_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
)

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

# Gradients. The forward function also returns the values needed by the backward pass.
result, context = multi_head_attention_forward(layer, x)
grad_output = result.output  # of the loss sum(output**2) / 2
gradients = multi_head_attention_backward(context, grad_output)
gradients.input  # (2, 6, 16)
gradients.query.weight  # (16, 16), like W_Q
gradients.attention.scores  # (2, 4, 6, 6), one matrix per head

# The same layer in blocks: no T x T array in either pass, and no weights unless requested
blockwise = BlockwiseAttention(layer, query_block_size=4, key_block_size=4)
output, weights = blockwise(x)  # (2, 6, 16), None
result, context = blockwise_layer_forward(blockwise, x)  # keeps two numbers per query, no weights
gradients = blockwise_layer_backward(context, result.output)  # recomputes the weights

# Incremental decoding of a causal layer
cached = CachedAttention(causal)
cache = cached.new_cache(batch_size=2, capacity=6)
prompt, _ = cached.prefill(x[:, :4], cache)  # (2, 4, 16)
token, _ = cached.decode(x[:, 4:5], cache)  # (2, 1, 16); projects one token only
cache.nbytes, cache.allocated_nbytes  # five tokens stored, room for six
```

Complete scripts are [examples/basic_attention.py](examples/basic_attention.py) and [examples/cached_decoding.py](examples/cached_decoding.py).

## Numerical Stability

* Softmax subtracts the maximum over the unmasked entries and neither overflows nor divides by
  zero.
* float16 inputs are accumulated in float32 and rounded once. float32 and float64 are processed
  in their own precision. Operands of different dtypes are rejected.
* NaN and infinite inputs raise `ValueError`. Overflow caused by finite inputs raises
  `FloatingPointError`. Neither is propagated silently.
* The softmax derivative does not lose accuracy for nearly one-hot weights. float16 gradients are
  accumulated in float32 through the whole layer; those below 3e-8 become zero.
* The blockwise backward pass has the same absolute accuracy, but loses the *relative* accuracy of the gradient of single queries whose
  weights are nearly one-hot; see [docs/memory_efficient_backward.md](docs/memory_efficient_backward.md#accuracy-for-saturated-weights).

The full contract, the error analysis and measured errors are in
[docs/numerical_stability.md](docs/numerical_stability.md).

## Validation

```
python -m pytest
python -m pytest tests/test_reference.py tests/test_backward_reference.py tests/test_blockwise_reference.py tests/test_cached_reference.py -rP  # PyTorch differences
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

**Gradients** are checked by central differences for every input and parameter, against PyTorch
autograd, and by identities such as the equality of shared key/value gradients with sums over copies.
Worst case over all 14 test problems:

| Check | Max. absolute | Normalised or relative to largest entry |
|---|---|---|
| Central differences, float64, step 1e-5 | 1.4e-09 | 3.9e-10 |
| PyTorch autograd, float64 | 3.9e-14 | 10.1 ε |
| PyTorch autograd, float32 | 1.7e-05 | 8.7 ε |
| float32 against float64 | 3.9e-06 | 2.2e-07 |
| float16 against float64 | 1.1e-02 | 9.0e-04 |

Blockwise attention is compared with dense attention, float64, central differences and PyTorch autograd. Largest normalised errors
over output and gradients:

| Comparison | float32 | float64 |
|---|---|---|
| Blockwise against dense | 5.9e-7 | 1.4e-15 |
| Blockwise against PyTorch autograd | 5.3e-7 | 1.6e-15 |
| Blockwise against central differences | not run | 3.3e-10 |

Cached decoding is compared with the uncached layers for token-by-token, chunked and prefill-plus-decode evaluation, and with an independent PyTorch decoder that uses the same weights, concatenated
keys and values and a mask made from absolute positions. Largest differences from PyTorch:

| Cached decoding against PyTorch | float32 | float64 |
|---|---|---|
| Multi-head, grouped-query and multi-query, dense | 1.1e-06 | 1.8e-15 |
| The same, blockwise | 1.0e-06 | 1.8e-15 |
| Sliding window with ring buffer | 7.2e-07 | 8.9e-16 |
| Token by token against `torch.nn.MultiheadAttention` | 3.6e-07 | 1.3e-15 |

Definitions, step-size study and all results are in
[docs/gradient_validation.md](docs/gradient_validation.md).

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

**Gradients of random layers** ([docs/gradient_dynamics.md](docs/gradient_dynamics.md)):

* Without the factor $1/\sqrt{d_k}$, the median query gradient falls by a factor of 150 from $d_k = 16$ to 1024, while
  the norm of the whole query gradient *grows* by 3.7. With it, neither changes.
* A causal mask concentrates gradients on early tokens: 88 % of the squared value gradient falls on the first quarter
  of 1024 positions.
* Heads with identical attention weights can have uncorrelated gradients.
* The gradient of a key/value head shared by $r$ query heads grows like $\sqrt r$ for independent and like $r$ for
  identical query heads.

The backward pass takes 1.8 to 2.3 times as long as the forward pass (theory: 2.0 times the operations).

**Learning** ([docs/learning_experiment.md](docs/learning_experiment.md)). Trained with these gradients and plain SGD, one attention
layer learns key-value retrieval: 100 % validation accuracy against 12 % untrained and 33 % for the best prediction
without the query, and over 99 % on key-value combinations that never occurred in training.

**Blockwise attention.** One head, $d = 64$, float32, no mask, blocks of 256, one BLAS thread. Peaks are allocations in addition to the operands:

| $T$ | | Forward, ms | Backward, ms | Forward peak, MiB | Backward peak, MiB |
|---|---|---|---|---|---|
| 1024 | dense | 4.46 | 7.68 | 5.25 | 12 |
| 1024 | blockwise | 4.01 | 7.63 | 0.582 | 1.29 |
| 16384 | dense | 1,356 | 2,160 | 1,284 | 3,072 |
| 16384 | blockwise | 1,012 | 1,919 | 5.14 | 13 |

Memory grows linearly, latency still quadratically. Blockwise attention is slower than dense attention for short sequences, for small blocks and, at $T = 2048$, for
$d = 256$. All measurements are in [docs/memory_scaling_analysis.md](docs/memory_scaling_analysis.md).

**Cached decoding.** One layer, $d = 256$, eight heads, float32, one BLAS thread, 64 new tokens:

| Prompt | Method | Median step, ms | Tokens/s | Speed-up |
|---|---|---|---|---|
| 256 tokens | whole layer again | 3.63 | 277 | 1 |
| 256 tokens | last query only, no cache | 0.664 | 1,510 | 5.45 |
| 256 tokens | cached | 0.095 | 10,147 | 36.6 |
| 1024 tokens | whole layer again | 42.5 | 23 | 1 |
| 1024 tokens | last query only, no cache | 2.39 | 416 | 17.8 |
| 1024 tokens | cached | 0.121 | 7,634 | 326 |

* **Memory.** Measured cache sizes equal the formula. For $d = 512$, 16 heads and 4096 tokens, a layer stores 16 MiB with 16, 4 MiB with four and 1 MiB with
  one key/value head. Latency falls much less, from 0.586 to 0.359 ms. Eight key/value heads are even slower than 16, because of a kernel of the matrix library.
* **A cached step is not constant.** It takes 0.145 ms at 1024 and 1.16 ms at 16384 tokens. A ring buffer with a window of 256 tokens keeps memory at 0.500 MiB, where a full cache of
  65,536 tokens takes 128 MiB, but computes a different function.
* **float16 storage** halves the cache and raises the relative error from 4.2e-7 to 1.3e-4. *Summing* in float16 fails: with 16,384 equal scores, the sum stops at 2048.
* **Allocation.** Concatenating per token takes 105 times as long as writing 5000 tokens into a preallocated buffer.

All measurements are in [docs/cache_benchmark_results.md](docs/cache_benchmark_results.md).

From the repository root:

```
python experiments/scaling_analysis.py   # writes experiments/results/scaling_analysis*.csv
python experiments/numerical_error.py    # writes experiments/results/numerical_error.csv
python -m experiments.architecture_comparison grid     # about 6 minutes, up to 15 GiB of memory
python -m experiments.architecture_comparison latency  # about 7 minutes
python -m experiments.sliding_window_analysis          # about 3 minutes
python -m experiments.head_analysis
python -m experiments.gradient_checking           # finite differences and precision
python -m experiments.gradient_scaling            # the gradient experiments take seconds each
python -m experiments.temperature_analysis
python -m experiments.sequence_gradient_analysis
python -m experiments.head_gradient_analysis
python -m experiments.shared_kv_gradients
python -m experiments.learning_experiment         # about 30 seconds
python -m experiments.backward_cost               # timing, needs an idle machine
python -m experiments.online_softmax_analysis
python -m experiments.blockwise_validation        # about 30 seconds
python -m experiments.blockwise_memory_scaling    # about 2 minutes, up to 5 GiB of memory, needs an idle machine
python -m experiments.block_size_analysis         # about 3 minutes, needs an idle machine
python -m experiments.recomputation_analysis      # about 1 minute, needs an idle machine
python -m experiments.blockwise_learning          # about 2 minutes
python -m experiments.cache_benchmark             # the cache experiments take 2 minutes together,
python -m experiments.decoding_scaling            # need an idle machine and up to 3 GiB of memory
python -m experiments.sliding_cache_analysis
python -m experiments.cache_precision
python -m experiments.cache_allocation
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
* M. Milakov, N. Gimelshein. Online normalizer calculation for softmax. 2018.
  [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)
* M. N. Rabe, C. Staats. Self-attention Does Not Need O(n²) Memory. 2021.
  [arXiv:2112.05682](https://arxiv.org/abs/2112.05682)
* T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness. Advances in Neural Information Processing Systems 35, 2022.
  [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
* T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. 2023.
  [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
* R. Pope, S. Douglas, A. Chowdhery, J. Devlin, J. Bradbury, A. Levskaya, J. Heek, K. Xiao, S. Agrawal, J. Dean. Efficiently Scaling Transformer Inference. 2022.
  [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
* A. Q. Jiang et al. Mistral 7B. 2023. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
* H. Touvron et al. Llama 2: Open Foundation and Fine-Tuned Chat Models. 2023.
  [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
* W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. Efficient Memory Management for Large Language Model Serving with
  PagedAttention. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)

Released under the [MIT License](LICENSE).
