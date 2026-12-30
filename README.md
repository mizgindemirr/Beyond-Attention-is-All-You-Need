# Beyond Attention Is All You Need

### Understanding Attention from the Inside Out

A first-principles exploration of attention mechanisms — from mathematical foundations and learning dynamics to memory-efficient computation and autoregressive inference.

Implemented entirely from scratch in NumPy, with manually derived gradients, numerical validation, reproducible experiments, and analysis of modern attention architectures.

The code is written to be read and checked: every result is compared with something independent, up to the attention layers of three pretrained language models. It is **not** a fast attention kernel, a FlashAttention implementation for GPUs, an
inference engine or a language model. The library (`attention-from-scratch`) depends on NumPy only; PyTorch and Transformers are optional and serve as references.

## Mechanisms

| Component | Interface |
|---|---|
| Softmax and scaled dot-product attention with masks | `softmax`, `scaled_dot_product_attention` |
| Self-, causal and cross-attention | `SelfAttention`, `CrossAttention` |
| Multi-head, grouped-query and multi-query attention | `MultiHeadAttention`, `GroupedQueryAttention`, `MultiQueryAttention` |
| Sliding-window attention | `SlidingWindowAttention` |
| Online softmax and blockwise attention with linear memory | `online_softmax_*`, `BlockwiseAttention` |
| Key/value caches, prefill and incremental decoding | `KVCache`, `SlidingKVCache`, `CachedAttention` |
| Backward passes of all full-sequence mechanisms | `attention.backward` |
| Numerical gradients and error measures | `numerical_gradient`, `compare_gradients` |
| Statistics of heads, patterns and gradients, head removal | `attention.analysis` |
| Attention layers of GPT-2, SmolLM2 and Qwen2.5 | `attention.analysis.pretrained` |

## Installation

Python 3.10 or later and NumPy 1.26 or later are required. The package is not published on PyPI. Install the released version:

```
python -m pip install https://github.com/mizgindemirr/Beyond-Attention-is-All-You-Need/releases/download/v1.0.0/attention_from_scratch-1.0.0-py3-none-any.whl
```

or work with a copy of this repository, which also contains the tests and experiments:

```
git clone https://github.com/mizgindemirr/Beyond-Attention-is-All-You-Need.git
cd Beyond-Attention-is-All-You-Need
python -m pip install .                  # library only
python -m pip install -e ".[test]"       # with pytest
python -m pip install -e ".[reference]"  # with pytest and PyTorch
python -m pip install -e ".[pretrained]" # with PyTorch and Transformers, needs Python 3.11 or later
```

## Quick start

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

Complete scripts: [basic_attention.py](examples/basic_attention.py), [cached_decoding.py](examples/cached_decoding.py) and
[pretrained_attention.py](examples/pretrained_attention.py), which downloads GPT-2.

**Conventions.** Shapes are `(..., heads, length, dimension)`. Masks are boolean and `True` means that a query **may** attend to a key. A query without admissible keys gets zero weights
and a zero output. float16 is accumulated in float32; operands of different dtypes are rejected. NaN and infinity raise `ValueError`, overflow raises `FloatingPointError`.

## Mathematical foundations

$$
\mathrm{Attention}(Q, K, V) = P V, \qquad P = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right)
$$

For an upstream gradient $G$, with $\bar X$ the gradient of the loss with respect to $X$:

$$
\bar V = P^\top G, \quad \bar P = G V^\top, \quad
\bar Z_t = P_t \odot (\bar P_t - \langle P_t, \bar P_t \rangle), \quad
\bar Q = \tfrac{1}{\sqrt{d_k}} \bar Z K, \quad \bar K = \tfrac{1}{\sqrt{d_k}} \bar Z^\top Q .
$$

A key/value head shared by several query heads receives the sum of their gradients.

## Architectures

For $T$ tokens, $h$ query heads, $g$ key/value heads, head width $d_k$ and window $W$:

| Mechanism | Same function as dense attention | Time | Working memory | Cache for $L$ tokens |
|---|---|---|---|---|
| Multi-head | yes | $O(h T^2 d_k)$ | $O(h T^2)$ | $2 L h d_k$ |
| Grouped-query, multi-query ($g = 1$) | own parameters | $O(h T^2 d_k)$ | $O(h T^2)$ | $2 L g d_k$ |
| Sliding window | no, limited context | $O(h T W d_k)$ | $O(h T W)$ | $2 W g d_k$ |
| Blockwise evaluation, blocks $b_q \times b_k$ | yes | $O(h T^2 d_k)$ | $O(h (b_q b_k + (b_q + b_k) d_k + T))$ | unchanged |

Sharing key/value heads saves memory, not score matrices. Blockwise evaluation has linear memory, but quadratic time. A cached step still takes $O(L)$ time.

## Validation

`python -m pytest` runs offline. Tests of missing optional packages are skipped. `python -m pytest -m pretrained` uses real weights from the local cache. The references are hand calculations, scalar loops, a 50-digit
evaluation, central differences and PyTorch 2.16.0. Largest errors:

| Forward, absolute difference from PyTorch | float32 | float64 |
|---|---|---|
| Multi-head attention, causal with padding | 9.5e-07 | 1.8e-15 |
| Grouped-query attention, 1 to 8 key/value heads | 7.2e-07 | 1.3e-15 |
| Sliding window | 5.4e-07 | 1.8e-15 |
| Cached decoding, dense | 1.1e-06 | 1.8e-15 |

| Backward, normalised error | float32 | float64 |
|---|---|---|
| Central differences | – | 3.9e-10 |
| PyTorch autograd, attention | 8.7 ε | 10.1 ε |
| Blockwise against PyTorch autograd | 5.3e-07 | 1.6e-15 |

## Pretrained models

All attention layers of three models were evaluated in NumPy on their real activations and compared with Transformers 5.27.1. Relative errors in float32, median over layers and inputs:

| | GPT-2 Small | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|---|
| Query heads, key/value heads | 12, 12 | 9, 3 | 14, 2 |
| Attention function only, head outputs | 1.1e-7 | 1.1e-7 | 1.1e-7 |
| Complete layer, output | 1.1e-6 | 8.5e-7 | 1.2e-6 |
| Gradients of the language-model loss, normalised | 3.3e-7 | 4.2e-7 | 5.8e-7 |
| Cache of all layers, 1024 tokens | 72 MiB | 45 MiB | 24 MiB |

* With cached NumPy layers in place of all attention modules, the models generate the same 40 tokens for each of three prompts.
* **Patterns.** On average, 37 to 44 % of the weight of a head falls on the first token. Single heads attend almost only to the previous token or to the token after an earlier copy.
* **Head removal.** Most of the 750 heads have little effect on their own, and a few have a large one. The head of SmolLM2 with the most weight on the first token has the smallest effect of all.
  In two of the three models, heads with similar weights are cheaper to remove than dissimilar ones. Entropy does not help to choose.

These are descriptions of three small models on short texts. Attention weights are not explanations, and the models differ in far more than their attention.

## Memory and decoding

One BLAS thread on an AMD Ryzen 9 7900, NumPy 2.5.4, float32. The figures describe this implementation, not optimised kernels.

| One head, $d = 64$, $T = 16384$ | Forward, ms | Backward, ms | Forward peak, MiB | Backward peak, MiB |
|---|---|---|---|---|
| dense | 1,356 | 2,160 | 1,284 | 3,072 |
| blockwise, 256 × 256 | 1,012 | 1,919 | 5.14 | 13 |

| One layer, $d = 256$, eight heads, prompt of 1024 | Median step, ms | Tokens/s | Speed-up |
|---|---|---|---|
| whole layer again | 42.5 | 23 | 1 |
| last query only, no cache | 2.39 | 416 | 17.8 |
| cached | 0.121 | 7,635 | 326 |

Blockwise evaluation is slower than dense evaluation for short sequences and single-token steps. Sixteen times fewer key/value heads reduce the cache by 16, but the latency of a step only by 1.6.

## Documentation

| Topic | Documents |
|---|---|
| Summary of the project | [final research report](docs/final_research_report.md), [changelog](CHANGELOG.md) |
| Foundations | [mathematics](docs/mathematical_foundations.md), [numerical stability](docs/numerical_stability.md), [architectures](docs/attention_architectures.md), [complexity](docs/computational_complexity.md) |
| Gradients | [derivations](docs/backward_derivations.md), [validation](docs/gradient_validation.md), [dynamics](docs/gradient_dynamics.md), [learning experiment](docs/learning_experiment.md) |
| Linear memory | [online softmax](docs/online_softmax.md), [blockwise attention](docs/blockwise_attention.md), [backward pass](docs/memory_efficient_backward.md), [measurements](docs/memory_scaling_analysis.md), [relation to FlashAttention](docs/flash_attention_foundations.md) |
| Decoding | [caches](docs/kv_cache.md), [decoding](docs/autoregressive_decoding.md), [complexity](docs/inference_complexity.md), [measurements](docs/cache_benchmark_results.md) |
| Pretrained models | [reconstruction, gradients, decoding](docs/pretrained_model_analysis.md), [heads and their removal](docs/head_specialization.md), [head statistics](docs/head_analysis.md) |
| Method | [benchmark methodology](docs/benchmark_methodology.md), [contributing](CONTRIBUTING.md) |

## Reproducibility

Every experiment is a module of `experiments/`, for example `python -m experiments.gradient_checking`. Seeds are fixed, and results are written to `experiments/results/` together with the environment. The commands, run times and
memory needs are listed in [benchmark_methodology.md](docs/benchmark_methodology.md#reproduction). The pretrained experiments need 1.8 GB of models at fixed revisions, which are not part of the repository:

```
python -m experiments.pretrained_common --download
```

## Limitations

* CPU and NumPy only. Latencies do not transfer to other hardware or libraries.
* No automatic differentiation, no complete Transformer, no training of language models, no quantised, paged or distributed cache.
* The adapters support exactly three model types with their default options and reject everything else.
* The blockwise backward pass loses the *relative* accuracy of single queries with nearly one-hot weights; see [the analysis](docs/memory_efficient_backward.md#accuracy-for-saturated-weights).
* The tests pass on Windows and Linux with Python 3.10 to 3.13. All experiments, and the tests with real weights, ran on Windows with Python 3.12 only.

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
* J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2021.
  [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
* W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. Efficient Memory Management for Large Language Model Serving with
  PagedAttention. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)

## Contributors

* [mizgindemirr](https://github.com/mizgindemirr)

## Licence

[MIT](LICENSE). To cite the software, use [CITATION.cff](CITATION.cff). The pretrained models have their own licences (MIT for GPT-2, Apache-2.0 for SmolLM2 and Qwen2.5).
