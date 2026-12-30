# Mathematical Foundations

This document states, for every implemented operation, its definition, tensor shapes,
arithmetic cost and memory requirement.

## Notation

| Symbol | Meaning |
|---|---|
| $T$, $S$ | query and key/value sequence length |
| $d_k$, $d_v$ | key and value dimension |
| $d_q$, $d_s$ | feature dimension of the query sequence and of the source sequence |
| $h$ | number of heads; $d_k$ and $d_v$ are dimensions per head |
| $d_o$ | output dimension of $W_O$, equal to $d_q$ by default |
| $B$ | product of all leading batch dimensions (1 without a batch) |

Sequences are stored as rows. Shapes omit the leading batch dimensions, which every
operation accepts and which follow NumPy broadcasting rules. Memory refers to newly
allocated arrays, counted in elements; for float16 inputs, intermediates use float32 and
therefore twice the bytes per element.

## Summary

| Operation | Input | Output | Time | Memory |
|---|---|---|---|---|
| `softmax` | $N$ elements | same shape | $O(N)$ | $O(N)$ |
| `LinearProjection` | $(L, d_{in})$ | $(L, d_{out})$ | $O(B L d_{in} d_{out})$ | $O(B L d_{out})$ |
| `dot_product_scores` | $(T, d_k), (S, d_k)$ | $(T, S)$ | $O(B T S d_k)$ | $O(B T S)$ |
| `scaled_dot_product_attention` | $(T, d_k), (S, d_k), (S, d_v)$ | $(T, d_v)$, $(T, S)$ | $O(B T S (d_k + d_v))$ | $O(B T S + B T d_v)$ |
| `SelfAttention` | $(T, d_q)$ | $(T, d_v)$, $(T, T)$ | $O(B T d_q (d_k + d_v) + B T^2 (d_k + d_v))$ | $O(B T^2 + B T (d_k + d_v))$ |
| `CrossAttention` | $(T, d_q), (S, d_s)$ | $(T, d_v)$, $(T, S)$ | $O(B T d_q d_k + B S d_s (d_k + d_v) + B T S (d_k + d_v))$ | $O(B T S + B (T + S)(d_k + d_v))$ |
| `MultiHeadAttention` | $(T, d_q), (S, d_s)$ | $(T, d_o)$, $(h, T, S)$ | $O(B h (T d_q d_k + S d_s (d_k + d_v) + T S (d_k + d_v) + T d_v d_o))$ | $O(B h (T S + (T + S)(d_k + d_v)) + B T d_o)$ |
| `causal_mask` | $T$ | $(T, T)$ | $O(T^2)$ | $O(T^2)$ |
| `padding_mask` | $(B)$ | $(B, S)$ | $O(B S)$ | $O(B S)$ |
| `combine_masks` | broadcastable masks | broadcast shape | $O(B T S)$ per mask | $O(B T S)$ |

Causal attention performs the full $T \times S$ computation and then discards the masked
scores. It does not exploit the triangular structure.

## Softmax

For a support set $A$ of admissible entries,

$$
p_i = \frac{e^{x_i}}{\sum_{j \in A} e^{x_j}} \quad (i \in A), \qquad p_i = 0 \quad (i \notin A).
$$

Softmax is invariant under $x \mapsto x + c$. The implementation uses
$c = -\max_{j \in A} x_j$; see [numerical_stability.md](numerical_stability.md). If
$A = \emptyset$ the quotient is undefined, and the implementation defines $p = 0$.

Its Jacobian is $J = \mathrm{diag}(p) - p p^\top$. For uniform $p$ over $n$ entries
$\lVert J \rVert_F = \sqrt{n-1}/n$; for a one-hot $p$, $J = 0$.

## Query, key and value projections

$$
Q = X W_Q, \qquad K = Y W_K, \qquad V = Y W_V,
$$

with $W_Q \in \mathbb{R}^{d_q \times d_k}$, $W_K \in \mathbb{R}^{d_s \times d_k}$,
$W_V \in \mathbb{R}^{d_s \times d_v}$. A bias can be enabled but is off by default, as in
the original formulation. Weights are drawn from the Glorot uniform distribution
$U(-a, a)$, $a = \sqrt{6 / (d_{in} + d_{out})}$.

## Scaled dot-product attention

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V,
$$

where the softmax acts on each row, that is, over the keys. Every output row is a convex
combination of the rows of $V$.

* **Self-attention** uses $Y = X$.
* **Cross-attention** takes $X$ and $Y$ from different sequences, possibly with $T \neq S$
  and $d_q \neq d_s$.
* **Causal attention** is self-attention with the support restricted to $s \le t$.

`SelfAttention` and `CrossAttention` are single-head and have no output projection; $W_O$ is
part of multi-head attention. Multi-query, grouped-query and sliding-window attention are defined in
[attention_architectures.md](attention_architectures.md).

## Multi-head attention

$$
\mathrm{MultiHead}(X, Y) = [H_1; \ldots; H_h] \, W_O, \qquad
H_i = \mathrm{Attention}(X W_Q^{(i)}, Y W_K^{(i)}, Y W_V^{(i)}),
$$

with $W_Q^{(i)} \in \mathbb{R}^{d_q \times d_k}$, $W_K^{(i)} \in \mathbb{R}^{d_s \times d_k}$,
$W_V^{(i)} \in \mathbb{R}^{d_s \times d_v}$ and $W_O \in \mathbb{R}^{h d_v \times d_o}$.

The matrices of all heads are stored side by side, for example
$W_Q = [W_Q^{(1)}, \ldots, W_Q^{(h)}] \in \mathbb{R}^{d_q \times h d_k}$. One product $X W_Q$
of shape $(T, h d_k)$ is reshaped to $(h, T, d_k)$, and the head axis is treated as a further
batch dimension of scaled dot-product attention. This is algebraically identical to evaluating
the heads separately.

* Scores are divided by the square root of the dimension *per head*, $\sqrt{d_k}$.
* By default $d_k = d_v = d_q / h$, as in the original architecture. The attention and
  projection cost is then, up to $W_O$, that of a single head with full dimension; the memory
  for the weights grows by the factor $h$.
* Masks have no head axis and apply to all heads. The weights are returned per head and are
  not averaged.
* If no key is admissible for a query, all heads are zero and the output is $W_O$ applied to
  zero, that is, zero, or the bias of the output projection if one is used.
* Glorot limits are computed from the joint matrices, with fan-out $h d_k$ or $h d_v$.

## Masks

A mask is a boolean array $M$ broadcastable to $(\ldots, T, S)$. $M_{ts} = \text{True}$
means that query $t$ may attend to key $s$. Masking is equivalent to replacing the score by
$-\infty$, or to removing the key for that query.

| Mask | Definition |
|---|---|
| Causal | $M_{ts} = (s \le t)$ |
| Padding | $M_{bts} = (s < \ell_b)$ for sequence length $\ell_b$, independent of $t$ |
| Combined | logical AND of all masks |

A padding mask has shape $(B, S)$ and must be expanded to $(B, 1, S)$. The layers do this
for their `key_padding_mask` argument; users of the functional interface call
`expand_key_padding_mask`. Key padding removes positions as keys only: outputs at padded query
positions are still computed. They can be ignored downstream, or set to zero by additionally
passing `expand_query_padding_mask(valid)` of shape $(B, T, 1)$ as an attention mask.

If no key is admissible for a query, its weights and its attention output are zero.

## Why the scores are divided by $\sqrt{d_k}$

Let the components of $q$ and $k$ be independent with zero mean and unit variance. Then
$z = q^\top k$ has mean zero and variance $d_k$, so $z / \sqrt{d_k}$ has unit variance
(Vaswani et al., 2017, footnote 4).

For normal components the statement can be sharpened. Conditioned on $q$, the scores against
different keys are i.i.d. $N(0, \lVert q \rVert^2)$, and $\lVert q \rVert^2 / d_k \to 1$. The
weights thus behave like a softmax of i.i.d. $N(0, \sigma^2)$ logits with $\sigma^2 = 1$
(scaled) or $\sigma^2 = d_k$ (unscaled). This is the random-energy model (Derrida, 1981)
with inverse temperature $\sigma$. For a large number of keys $n$ it predicts:

1. For $\sigma^2 < 2 \ln n$ the weights are spread over many keys, with entropy
   $H \approx \ln n - \sigma^2 / 2$.
2. For $\sigma^2 > 2 \ln n$ the weights condense onto a few keys and $H$ stays bounded as
   $n$ grows.

With $n = 64$ the transition lies near $\sigma^2 = 8.3$. Scaled attention is on the first
side for every $d_k$; unscaled attention is on the second for every $d_k$ tested.

**Decay of the Jacobian.** For large $\sigma$ only the two largest logits matter. With
$p = 1/(1 + e^{-\sigma g})$ and $g$ the gap between the two largest of $n$ standard normal
variables, $\lVert J \rVert_F = 2 p (1 - p)$, and

$$
\mathbb{E} \lVert J \rVert_F \approx \int_0^\infty 2 p (1-p) f_g(0)\, dg
= \frac{f_g(0)}{\sigma},
\qquad f_g(0) = n (n-1) \int \varphi(x)^2 \, \Phi(x)^{n-2} \, dx .
$$

For $n = 64$, $f_g(0) \approx 2.344$. The *mean* norm of unscaled attention hence decays only
as $d_k^{-1/2}$, because a fraction of order $1/\sigma$ of the queries has two nearly tied
keys. The norm of a *typical* query with fixed gap $g$ decays exponentially, as
$e^{-g\sqrt{d_k}}$. Mean and median must be distinguished when discussing vanishing
gradients.

## Scaling experiment

`experiments/scaling_analysis.py` tests these statements. The measured values are in
`experiments/results/`.

**Assumptions.** Independent standard normal queries and keys; 64 keys, 256 queries, 30
independent replicates, seed 0, float64. Trained queries and keys are correlated and
anisotropic, so the results describe behaviour near initialisation, not trained models.

**Reference.** Softmax statistics for i.i.d. $N(0, \sigma^2)$ logits, estimated from 50 000
independent rows. The variance reference $\sigma^2$ is exact.

Mean ± standard deviation over replicates, reference in brackets, unscaled attention:

| $d_k$ | Score variance | Entropy (nats) | Max. probability | Saturated (≥ 0.99) | Mean $\lVert J\rVert_F$ | Median $\lVert J\rVert_F$ |
|---|---|---|---|---|---|---|
| 16 | 16.0 ± 1.0 [16] | 1.373 ± 0.070 [1.314] | 0.582 ± 0.021 [0.592] | 0.020 ± 0.012 [0.018] | 0.293 ± 0.009 [0.296] | 0.327 ± 0.006 [0.335] |
| 32 | 32.2 ± 0.9 [32] | 0.877 ± 0.034 [0.862] | 0.709 ± 0.012 [0.710] | 0.087 ± 0.018 [0.082] | 0.254 ± 0.008 [0.257] | 0.298 ± 0.012 [0.303] |
| 64 | 63.9 ± 1.5 [64] | 0.585 ± 0.035 [0.577] | 0.790 ± 0.015 [0.793] | 0.194 ± 0.027 [0.194] | 0.214 ± 0.012 [0.211] | 0.207 ± 0.032 [0.196] |
| 128 | 127.8 ± 2.2 [128] | 0.393 ± 0.031 [0.383] | 0.852 ± 0.012 [0.856] | 0.328 ± 0.033 [0.340] | 0.167 ± 0.011 [0.163] | 0.093 ± 0.025 [0.082] |
| 256 | 255.9 ± 4.0 [256] | 0.262 ± 0.019 [0.261] | 0.899 ± 0.009 [0.899] | 0.475 ± 0.029 [0.481] | 0.122 ± 0.009 [0.123] | 0.025 ± 0.009 [0.022] |
| 512 | 511.1 ± 7.4 [512] | 0.185 ± 0.020 [0.181] | 0.926 ± 0.010 [0.928] | 0.600 ± 0.028 [0.602] | 0.094 ± 0.011 [0.092] | 0.0040 ± 0.0019 [0.0036] |
| 1024 | 1026 ± 13 [1024] | 0.128 ± 0.012 [0.125] | 0.948 ± 0.006 [0.949] | 0.702 ± 0.027 [0.703] | 0.069 ± 0.007 [0.067] | 0.0004 ± 0.0004 [0.0002] |

Scaled attention shows no dependence on $d_k$ within the replicate scatter: variance
0.998 to 1.005, entropy 3.683 to 3.689 of at most $\ln 64 = 4.159$, maximum probability
0.106 to 0.109, no saturated query, mean Jacobian norm 0.183 to 0.184.

**Comparison with theory.**

* The score variances agree with $1$ and $d_k$.
* The scaled entropy of 3.69 is close to the value for large $n$, $\ln 64 - 1/2 = 3.66$.
* The i.i.d. normal reference describes the unscaled weights well. The clearest deviations
  occur at $d_k = 16$: the median Jacobian norm is 6.4 standard errors below and the entropy 4.6 above the reference. They are expected:
  $\lVert q \rVert^2$ still fluctuates appreciably at small $d_k$.
* The mean unscaled Jacobian norm falls by a factor of 1.77 between $d_k = 256$ and $1024$,
  a local exponent of $-0.41$. Times $\sqrt{d_k}$ it rises from 1.17 at $d_k = 16$ to 2.21
  at $d_k = 1024$, below the asymptotic value 2.344. The asymptotic regime is approached but
  not reached in the tested range.
* At $d_k \le 64$ the unscaled mean norm is *larger* than the scaled one. Moderate
  concentration raises the Jacobian norm above that of a nearly uniform distribution. The
  loss of sensitivity caused by omitting the scale is an effect of large $d_k$ and is far more
  pronounced in the median than in the mean.

**Limitation.** $J$ is the derivative with respect to the softmax input. A gradient with
respect to $q$ also contains the factor $s K$, which is $\sqrt{d_k}$ times larger without
scaling. The results of this section must not be read as end-to-end gradients. Those are measured in
[gradient_dynamics.md](gradient_dynamics.md).

## References

* A. Vaswani et al. Attention Is All You Need. NeurIPS, 2017. arXiv:1706.03762.
* X. Glorot, Y. Bengio. Understanding the difficulty of training deep feedforward neural
  networks. AISTATS, 2010.
* B. Derrida. Random-energy model: An exactly solvable model of disordered systems. Physical
  Review B 24, 2613, 1981.
