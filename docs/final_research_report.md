# Beyond Attention Is All You Need: Implementation, Validation and Measurement of Attention Mechanisms in NumPy

Version 1.0.0. Every number is taken from a CSV file in `experiments/results/`, which the named script writes, or from the linked document, which names its script.

## 1. Abstract

This project implements attention mechanisms and their gradients in NumPy, without automatic differentiation, and tests them against independent references. It covers
multi-head, multi-query, grouped-query and sliding-window attention, a blockwise evaluation of forward and backward pass with linear memory, and decoding with key/value caches. The implementation
reproduces all 66 attention layers of GPT-2 Small, SmolLM2-135M and Qwen2.5-0.5B with real weights and activations: the median relative error of the layer output is about $10^{-6}$ in float32, and the
gradients of the language-model loss agree with PyTorch to a median normalised error of 3e-7 to 6e-7. With its cached layers in place of the original ones, the three models generate the same tokens. Measurements quantify known properties of attention: blockwise
evaluation reduces the peak memory of one head at 16,384 tokens from 1,284 to 5.14 MiB at unchanged quadratic time, and a cache makes decoding after 1,024 tokens 326 times faster than evaluating the whole layer for every token.
Removing single heads shows that similar attention weights are at most a weak indication of functional redundancy. All algorithms are known. The contribution is an independent, tested and documented implementation.

## 2. Introduction

Attention is simple to state and easy to implement slightly wrongly. Typical errors, such as a mask with the wrong polarity, a lost absolute position in a cache, a missing sum over shared heads or a float16 accumulation, do not
raise an exception. They change results a little. This project asks how closely a readable implementation can be verified, and what the usual claims about cost, stability and redundancy of attention amount to when measured.

What is **independent implementation and validation** of published methods: everything in sections 3 to 8. What is **measurement by this project**: sections 10 to 14. The measurements describe this implementation, one processor, three small
models and few texts. They confirm or illustrate known effects and are not claimed as discoveries.

The core depends on NumPy only. PyTorch and Transformers serve as references in optional tests and load the pretrained models.

## 3. Mathematical Foundations

For queries $Q \in \mathbb R^{T \times d_k}$, keys $K \in \mathbb R^{S \times d_k}$ and values $V \in \mathbb R^{S \times d_v}$ (Vaswani et al., 2017):

$$
Z = \frac{Q K^\top}{\sqrt{d_k}}, \qquad P = \mathrm{softmax}(Z + M), \qquad Y = P V ,
$$

with $M_{ts} \in \{0, -\infty\}$ from a boolean mask. A query without admissible keys has zero weights and a zero output by definition. The factor $1/\sqrt{d_k}$ keeps the variance of the scores at one if the
components of $Q$ and $K$ are independent with unit variance. In a multi-head layer, $Y = [H_1; \ldots; H_h] W_O$.

**Rotary positions** (Su et al., 2021) rotate the component pairs of queries and keys by angles proportional to the absolute position. Since rotations are orthogonal, scores depend on relative positions only, and the gradient is rotated back by the transposed matrix.

Derivations, shapes and complexities are in [mathematical_foundations.md](mathematical_foundations.md).

## 4. Attention Architectures

| Mechanism | Key/value heads | Scores per head | Reference in the tests |
|---|---|---|---|
| Multi-head | $g = h$ | $T \times S$ | `torch.nn.MultiheadAttention`, loops |
| Grouped-query (Ainslie et al., 2023) | $1 \le g \le h$ | $T \times S$ | explicit copies of the shared heads, PyTorch |
| Multi-query (Shazeer, 2019) | $g = 1$ | $T \times S$ | grouped-query with $g = 1$ |
| Sliding window (Beltagy et al., 2020) | any | $T \times W$ | dense attention with a banded mask |

Grouped-query attention reduces parameters and key/value tensors by $h/g$, but not the number of score matrices. A sliding window computes a different function with a limited context. See [attention_architectures.md](attention_architectures.md).

## 5. Manual Differentiation

With $\bar X = \partial L / \partial X$ and the upstream gradient $\bar Y$:

$$
\bar V = P^\top \bar Y, \quad \bar P = \bar Y V^\top, \quad \bar Z_t = P_t \odot (\bar P_t - \langle P_t, \bar P_t \rangle), \quad
\bar Q = \tfrac{1}{\sqrt{d_k}} \bar Z K, \quad \bar K = \tfrac{1}{\sqrt{d_k}} \bar Z^\top Q .
$$

The softmax derivative is evaluated as a vector-Jacobian product in $O(TS)$ instead of $O(TS^2)$. A shared key/value head receives the sum of the gradients of its query heads. Validation used three independent methods ([gradient_validation.md](gradient_validation.md)):

| Check | Largest normalised error |
|---|---|
| Central differences, float64, step $10^{-5}$ | 3.9e-10 |
| PyTorch autograd, float64 | 10.1 ε |
| PyTorch autograd, float32 | 8.7 ε |

The last two rows are the largest values over all attention problems; the softmax alone reaches 10.4 ε, mostly from the rounding of the reference. The derivations are in [backward_derivations.md](backward_derivations.md).

## 6. Numerical Stability

* The softmax subtracts the largest admissible score. No finite input overflows and no denominator is zero.
* float16 operands are accumulated in float32 and rounded once. Summing in float16 fails: with equal scores the sum stops at 2048 (`cache_accumulation.csv`).
* An absolute error of a score becomes a relative error of a weight. The error of the output is bounded to first order by $2 \varepsilon (1 + \kappa) (P|V|)$ with $\kappa_t = \max_s \sum_i |q_{ti} k_{si}| / \sqrt{d_k}$. The pretrained models support this
  estimate: Qwen2.5 has scores up to 1,728 and the largest errors, which are still only 1.08 times the bound.
* The usual form of the softmax derivative keeps its relative accuracy for nearly one-hot weights. The blockwise backward pass loses it for single queries, at unchanged absolute accuracy. A remedy was analysed but not added to the interface ([memory_efficient_backward.md](memory_efficient_backward.md#accuracy-for-saturated-weights)).

The contract for special values is in [numerical_stability.md](numerical_stability.md).

## 7. Memory-Efficient Attention

The softmax can be normalised without a complete row (Milakov and Gimelshein, 2018). For each query, the running maximum $c$, the sum $s$ of exponentials relative to $c$, and the weighted sum of the values are updated block by block and rescaled when $c$ changes. No $T \times S$ array exists, and the
memory in addition to inputs and output is $O(b_q b_k + (b_q + b_k) d + T)$ per head for blocks of $b_q \times b_k$. The backward pass stores $c$ and $s$ and recomputes the weights.

These are the algorithmic foundations of FlashAttention (Dao et al., 2022). FlashAttention itself is a GPU kernel whose gain comes from the memory hierarchy. **This project does not implement or measure such a kernel**; [flash_attention_foundations.md](flash_attention_foundations.md) lists the differences. See
also [online_softmax.md](online_softmax.md) and [blockwise_attention.md](blockwise_attention.md).

## 8. KV Caching and Decoding

In causal self-attention, keys and values of past tokens never change. A cache of $N_{layers} B L g (d_k + d_v)$ numbers replaces their repeated projection. Results must not depend on how a sequence is divided into chunks, which requires that

* the mask of a chunk is built from absolute positions,
* padding masks cover all cached tokens, not only the new ones,
* rotary angles continue at the absolute position, and
* a ring buffer for a sliding window evicts by age, although its storage order rotates.

Each of these is covered by tests against the uncached evaluation; see [kv_cache.md](kv_cache.md) and [autoregressive_decoding.md](autoregressive_decoding.md).

## 9. Experimental Methodology

* **Environment.** AMD Ryzen 9 7900, Windows 11, Python 3.12.10, NumPy 2.5.4 with OpenBLAS 0.3.34 on **one thread**; PyTorch 2.16.0 on the CPU; Transformers 5.27.1. Environment files (`*_environment.csv`) accompany the results.
* **Latency.** Methods are measured in turns after warm-up; medians, standard deviations and 95th percentiles are reported. **Memory.** Peak of the allocations traced by `tracemalloc`; the resident memory of a new process where stated.
* **Randomness.** Fixed seeds. Replicates are independent layers, sequences or texts, never queries of one sequence. Values are mean ± sample standard deviation unless stated otherwise.
* **Pretrained models.** Fixed revisions, evaluation mode, `eager` attention of the reference. Inputs are 8 samples in each of 8 categories written for this project (`experiments/prompts.py`), so that no data set has to be redistributed.
* **Consistency.** The figures in the documents were compared with the CSV files and the formulas with the source.

Details: [benchmark_methodology.md](benchmark_methodology.md).

## 10. Synthetic Experiments

**Scaling** (`scaling_analysis.csv`). For standard normal queries and 64 keys, the mean entropy of the weights is 3.69 nats for every $d_k$ with scaling. Without scaling it falls from 1.37 at $d_k = 16$ to 0.13 at $d_k = 1024$, where 70 % of the queries are saturated.

**Learning** ([learning_experiment.md](learning_experiment.md)). One attention layer trained with the manual gradients and plain SGD learns key-value retrieval: 100 % validation accuracy for multi-head, grouped-query and multi-query attention, against 12 to 14 % untrained and 32.7 % for the best predictor that
ignores the query. Combinations that never occurred in training are answered with at least 99.4 %. A window that is too short limits the accuracy to 56.5 %, close to the theoretical 57.1 %.

**Random heads** ([head_analysis.md](head_analysis.md)). Independent random heads already have a cosine similarity of 0.56 under a causal mask. This baseline has to be subtracted mentally from any statement about redundancy.

## 11. Pretrained Model Analysis

### 11.1 Reconstruction

`experiments/pretrained_reconstruction.py`, all layers, relative error in float32, maximum (median):

| | GPT-2, multi-head | SmolLM2, grouped | Qwen2.5, grouped |
|---|---|---|---|
| Attention core, head outputs | 2.9e-7 (1.1e-7) | 3.8e-7 (1.1e-7) | 8.3e-6 (1.1e-7) |
| Layer output | 2.6e-6 (1.1e-6) | 1.2e-6 (8.5e-7) | 4.6e-6 (1.2e-6) |
| Layer output, token by token | 2.2e-6 (1.1e-6) | 1.2e-6 (9.1e-7) | 3.2e-6 (1.1e-6) |

In float64 the GPT-2 layers agree to 7.2e-15. With all attention layers replaced by the cached NumPy layers, greedy generation of 40 tokens from three prompts per model gives identical tokens. A control with restarted positions gives errors of order one. See [pretrained_model_analysis.md](pretrained_model_analysis.md).

### 11.2 Attention patterns

Statistics for eight texts in each of eight categories are in [head_specialization.md](head_specialization.md).

* On average over all heads, 44, 37 and 39 % of the attention falls on the first token, against 3.5 % for uniform weights. This attention sink (Xiao et al., 2024) lowers entropy and rank and raises the similarity between heads.
* Single heads have clear patterns that recur in random tokens. L4H11 of GPT-2 puts 99.9 % of its weight on the previous token in prose; 9, 13 and 18 heads attend mostly to the token after an earlier copy in a repeated phrase, like the induction heads of Olsson et al. (2022).
* In the two models with rotary encoding, the preference for the first token vanishes if all tokens are equal, because the positions can then not be told apart. GPT-2 with learned positions keeps it.
* These are descriptions of patterns. They are neither explanations of the predictions nor proof of a function (Jain and Wallace, 2019).

### 11.3 Head removal

Head outputs were set to zero before the output projection, without retraining, on eight texts that were not used for the selection (`experiments/head_ablation.py`).

| Removal of a third of the heads of one layer, median KL divergence in nats | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Random, mean of five draws | 0.038 | 0.018 | 0.022 |
| Highest / lowest entropy | 0.043 / 0.030 | 0.016 / 0.016 | 0.024 / 0.025 |
| Highest / lowest similarity | 0.028 / 0.048 | 0.014 / 0.031 | 0.014 / 0.027 |

* A tenth of the heads accounts for 50 to 75 % of the sum of all single-head effects.
* Similarity of the weights and effect of the removal are only moderately related: the rank correlation within a layer is −0.07, −0.46 and −0.37. The norm of the contribution of a head to the layer output predicts the effect better (0.68 to 0.72).
* The strongest patterns can be irrelevant. The head of SmolLM2 with the most weight on the first token has the smallest effect of all 270.
* Removing the most similar heads is usually cheap, but not reliably: in one layer of Qwen2.5 this selection contained the most important head of the model.

## 12. Gradient Dynamics

**Random layers** ([gradient_dynamics.md](gradient_dynamics.md)). Without the factor $1/\sqrt{d_k}$, the *median* query gradient falls by a factor of about 150 between $d_k = 16$ and 1024, while the norm of the whole gradient *grows* by 3.7. "Unscaled attention has vanishing gradients" is true for the
typical query only. A causal mask concentrates value gradients on early tokens. The gradient of a head shared by $r$ query heads grows like $\sqrt r$ for independent and like $r$ for identical query heads.

**Pretrained layers** (`pretrained_gradient_statistics.csv`). To what extent do these observations recur?

| Observation on random layers | Pretrained models |
|---|---|
| Value gradients concentrate on early tokens | Recurs, much more strongly: the first token alone receives 76 to 93 % of the squared norm (median over layers), against 17 to 25 % after shuffling the weights |
| Heads with similar weights can have unrelated gradients | Recurs: similarity of the weights 0.65 to 0.77, mean absolute cosine of the score gradients 0.09 to 0.11 |
| Shared gradients grow like $\sqrt r$ | At or slightly below $\sqrt r$: 1.57 of 1.73 for $r = 3$, 2.38 of 2.65 for $r = 7$ (keys) |

The concentration also appears with a synthetic upstream gradient, so it mostly follows from the attention weights. These are gradients at the end of training and say nothing about the course of training.

## 13. Computational Complexity

For one layer, $T$ tokens, $h$ query and $g$ key/value heads of width $d_k = d_v$:

| | Time | Memory in addition to inputs and output |
|---|---|---|
| Dense | $O(h T^2 d_k)$ | $O(h T^2)$ |
| Sliding window | $O(h T W d_k)$ | $O(h T W)$ |
| Blockwise | $O(h T^2 d_k)$ | $O(h (b_q b_k + (b_q + b_k) d_k + T))$ |
| Cached step | $O(h L d_k)$ | $O(h L)$, cache $O(g L d_k)$ |

Sharing key/value heads reduces the cache, not the leading term of the time. Blockwise evaluation reduces memory, not the time. The backward pass takes 2.0 times the operations of the forward pass, and recomputing the weights adds 25 % to the backward pass. Derivations: [computational_complexity.md](computational_complexity.md) and
[inference_complexity.md](inference_complexity.md).

## 14. Performance and Memory Results

All values are measurements of this NumPy implementation on one CPU thread. They do not predict the behaviour of optimised kernels.

| Result | Value | Source |
|---|---|---|
| Blockwise forward, one head, $T = 16384$, peak | 1,284 → 5.14 MiB | [memory_scaling_analysis.md](memory_scaling_analysis.md) |
| Blockwise backward, same, peak | 3,072 → 13 MiB | same |
| Latency of the same forward pass | 1,356 → 1,012 ms | same |
| Cached against whole layer, prompt 256 and 1024 | 36.6× and 326× | [cache_benchmark_results.md](cache_benchmark_results.md) |
| Evaluating only the last query, no cache | 5.45× and 17.8× | same |
| Cached step at $L = 1024$ and 16384 | 0.145 and 1.16 ms | same |
| Cache for $d = 512$, $L = 4096$, $g = 16, 4, 1$ | 16, 4, 1 MiB | same |
| Step latency for $g = 16$ and $1$, same setting | 0.586 and 0.359 ms | same |
| Ring buffer, $w = 256$, after 65,536 tokens | 0.5 MiB instead of 128 MiB | same |
| float16 storage of the cache, relative error | 4.2e-7 → 1.3e-4 | same |
| Cache of the real layouts, 1024 tokens, float32: GPT-2, SmolLM2, Qwen2.5 | 72, 45, 24 MiB | `pretrained_cache_memory.csv` |

* The speed-up of the cache is far below the ratio of operations (1,057 at 1024 tokens), since a step then consists mostly of interpreter overhead.
* Sixteen times less cache makes a step only 1.6 times faster. With eight key/value heads it was even *slower* than with 16, because the matrix library uses another kernel.
* Blockwise attention is slower than dense attention for short sequences, small blocks and single-token steps.

## 15. Limitations

* **Hardware.** One CPU type and one BLAS library. Nothing here was measured on a GPU.
* **Models.** Three small models with one revision each. They differ in tokenizer, size and data, so no difference between them can be attributed to an architecture.
* **Inputs.** Eight short samples per category, English and Python. Statistics at 128 tokens; 512 tokens at most.
* **Interpretation.** Attention weights and head removal are descriptive. Removal without retraining measures how much this network relies on a head for these texts, not what the head "does", and joint removal is only sampled.
* **Agreement is not correctness.** An error common to this package and to the reference would remain undetected; hand calculations, a 50-digit evaluation and central differences reduce this risk.
* **Tested environments.** The tests pass on Windows and Linux with Python 3.10 to 3.13, and with the minimum versions NumPy 1.26 and PyTorch 2.1. All experiments, and the tests with real weights, ran on Windows with Python 3.12 only.
* **Scope.** No automatic differentiation, no complete Transformer, no training of language models, no distributed or quantised inference.

## 16. Conclusion

A direct NumPy implementation of attention can be verified to rounding error against real language models, in the forward pass, in the backward pass and in cached decoding. Deviations beyond the typical level had an identifiable
cause: large scores, float32 stages in the reference, or a gradient that is exactly zero. The measurements support the standard account of the costs, with qualifications that are often omitted: linear memory does not mean linear time, a cached step is not constant, and
sharing key/value heads saves memory much more than time. In the pretrained models, where a head attends says little about how much the prediction depends on it; the size of its contribution says more.

## 17. References

* J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebron, S. Sanghai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. 2023. arXiv:2305.13245
* L. Ben Allal et al. SmolLM2: When Smol Goes Big – Data-Centric Training of a Small Language Model. 2025. arXiv:2502.02737
* I. Beltagy, M. E. Peters, A. Cohan. Longformer: The Long-Document Transformer. 2020. arXiv:2004.05150
* T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022. arXiv:2205.14135
* T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. 2023. arXiv:2307.08691
* S. Jain, B. C. Wallace. Attention is not Explanation. NAACL 2019. arXiv:1902.10186
* P. Michel, O. Levy, G. Neubig. Are Sixteen Heads Really Better than One? NeurIPS 2019. arXiv:1905.10650
* M. Milakov, N. Gimelshein. Online normalizer calculation for softmax. 2018. arXiv:1805.02867
* C. Olsson et al. In-context Learning and Induction Heads. 2022. arXiv:2209.11895
* R. Pope et al. Efficiently Scaling Transformer Inference. 2022. arXiv:2211.05102
* Qwen Team. Qwen2.5 Technical Report. 2024. arXiv:2412.15115
* M. N. Rabe, C. Staats. Self-attention Does Not Need O(n²) Memory. 2021. arXiv:2112.05682
* A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever. Language Models are Unsupervised Multitask Learners. OpenAI, 2019.
* N. Shazeer. Fast Transformer Decoding: One Write-Head is All You Need. 2019. arXiv:1911.02150
* J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2021. arXiv:2104.09864
* A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, I. Polosukhin. Attention Is All You Need. NeurIPS 2017. arXiv:1706.03762
* E. Voita, D. Talbot, F. Moiseev, R. Sennrich, I. Titov. Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned. ACL 2019. arXiv:1905.09418
* T. Wolf et al. HuggingFace's Transformers: State-of-the-art Natural Language Processing. 2019. arXiv:1910.03771
* G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. Efficient Streaming Language Models with Attention Sinks. ICLR 2024. arXiv:2309.17453
