# Gradient Dynamics

Five controlled experiments on the gradients of attention. All weights and inputs are **random**. The
results describe the attention function under stated distributions. They are not measurements of trained
language models, in which queries, keys, values and upstream gradients are strongly dependent. Such measurements are in
[pretrained_model_analysis.md](pretrained_model_analysis.md#gradients).

## Common definitions

* Tables show mean ± sample standard deviation over independent replicates, not the standard error. Seeds
  are fixed; the CSV files can be regenerated up to the rounding of the BLAS library in use.
* The loss is $L = \langle R, Y \rangle$ with independent standard normal $R$ unless stated otherwise. The
  upstream gradient is then $R$ and does not depend on the output, so all differences are caused by attention.
* $\bar A = \partial L/\partial A$, $\lVert \cdot \rVert$ is the Frobenius norm, $Z$ the softmax input.
* The *Jacobian norm* $\lVert J_t \rVert_F$ of query $t$ depends on the weights alone. The gradient
  $\bar Z_t = J_t \bar P_t$ depends on the loss as well. The *transmission* is
  $\lVert \bar Z_t \rVert / \lVert \bar P_t \rVert$.
* A query is *saturated* here if its transmission is below $10^{-3}$. For comparison, uniform weights over 64 keys
  give $1/64 \approx 0.016$. The threshold is a convention.

**Jacobian norm and loss gradient.** For the linear loss, $\bar P = R V^\top$. Over random $V$ and $R$ the
entries of a row are uncorrelated with variance $d_v$, hence
$\mathbb E \lVert \bar Z \rVert^2 = d_v \sum_t \lVert J_t \rVert_F^2$. The Jacobian norm predicts the *score* gradient of
this loss on average. It does not predict the gradients of $Q$ and $K$, which contain the factor $s$ and the
other operand. For other losses it is only a bound, $\lVert \bar Z_t \rVert \le \lVert J_t \rVert_F \lVert \bar P_t \rVert$.

## A. Scaling by $1/\sqrt{d_k}$

`experiments/gradient_scaling.py`: 64 queries, 64 keys, $d_v = 64$, all standard normal, 20 replicates. Both variants
use the same arrays.

**Unscaled, linear loss**

| $d_k$ | $\lVert\bar Q\rVert$ | $\lVert\bar K\rVert$ | $\lVert\bar V\rVert$ | $\lVert\bar Z\rVert$ | mean Jacobian norm | median Jacobian norm | median $\lVert\bar Q_t\rVert$ | saturated | entropy |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 77 ± 8 | 78.2 ± 7 | 42.3 ± 2 | 19.6 ± 2 | 0.297 ± 0.01 | 0.329 ± 0.01 | 6.71 ± 0.9 | 0.0258 ± 0.02 | 1.4 ± 0.1 |
| 32 | 105 ± 16 | 107 ± 17 | 49.3 ± 2 | 18.9 ± 3 | 0.256 ± 0.02 | 0.297 ± 0.04 | 7.49 ± 2 | 0.0867 ± 0.03 | 0.886 ± 0.07 |
| 64 | 133 ± 13 | 135 ± 14 | 53.7 ± 2 | 16.8 ± 2 | 0.214 ± 0.02 | 0.201 ± 0.06 | 6.75 ± 2 | 0.168 ± 0.06 | 0.601 ± 0.07 |
| 128 | 159 ± 23 | 159 ± 23 | 56.9 ± 2 | 14.1 ± 2 | 0.161 ± 0.02 | 0.0915 ± 0.04 | 4.24 ± 2 | 0.322 ± 0.05 | 0.388 ± 0.05 |
| 256 | 211 ± 52 | 211 ± 52 | 59.4 ± 1 | 13.2 ± 3 | 0.12 ± 0.02 | 0.027 ± 0.02 | 1.97 ± 2 | 0.469 ± 0.07 | 0.255 ± 0.05 |
| 512 | 271 ± 55 | 271 ± 54 | 60 ± 1 | 12 ± 2 | 0.1 ± 0.02 | 0.0064 ± 0.005 | 0.545 ± 0.5 | 0.567 ± 0.04 | 0.196 ± 0.03 |
| 1024 | 288 ± 76 | 289 ± 76 | 61.6 ± 1 | 9.02 ± 2 | 0.0643 ± 0.02 | 4.1e-4 ± 6.5e-4 | 0.0437 ± 0.05 | 0.713 ± 0.06 | 0.119 ± 0.03 |

**Scaled**, range of the means over $d_k = 16, \ldots, 1024$

| Metric | Linear loss | Squared loss |
|---|---|---|
| $\lVert\bar Q\rVert$ | 11.9 to 12.1 | 13.9 to 15.2 |
| $\lVert\bar K\rVert$ | 11.9 to 12.2 | 14.1 to 16.2 |
| $\lVert\bar V\rVert$ | 12.5 to 12.8 | 14.9 to 15.6 |
| $\lVert\bar Z\rVert$ | 11.7 to 12.1 | 13.9 to 14.5 |
| mean Jacobian norm | 0.182 to 0.185 | 0.182 to 0.185 |
| median $\lVert\bar Q_t\rVert$ | 1.29 to 1.36 | 1.42 to 1.47 |
| saturated | 0 to 0 | 0 to 0 |
| entropy | 3.68 to 3.7 | 3.68 to 3.7 |

* With scaling no quantity shows a trend in $d_k$.
* Without scaling the *score* gradient falls by a factor of 2.2 between $d_k = 16$ and 1024, together with the mean
  Jacobian norm (4.6). At the same time the gradient of the *queries* **grows** by a factor of 3.7. Both follow from
  $\bar Q = s \bar Z K$: without the scale $s = 1$, and $\lVert \bar Q \rVert \approx \sqrt{d_k}\, \lVert \bar Z \rVert$
  ($\sqrt{1024} \cdot 9.02 = 289$).
* The total hides the distribution. The *median* query gradient falls by a factor of about 150, from 6.7 to 0.044, and
  71 % of the queries are saturated at $d_k = 1024$. A few queries whose two largest scores happen to be close
  receive very large gradients; most receive almost none. The spread over replicates grows accordingly.
* "Unscaled attention has vanishing gradients" is therefore true for the typical query at large $d_k$, but not for the
  norm of the whole gradient, and not at small $d_k$: for $d_k \le 64$ the unscaled Jacobian norm and all gradients are
  larger than with scaling.
* $\lVert \bar V \rVert$ rises towards $\sqrt{64 \cdot 64} = 64$, its value for one-hot weights, because $\bar V = P^\top G$ no longer
  averages over queries.

**Second loss.** With $L = \lVert Y - Y^{\ast} \rVert^2/2$ and standard normal targets, the upstream gradient depends on the
output. Magnitudes change, the pattern does not:

| $d_k$ | $\lVert\bar Q\rVert$ | $\lVert\bar Z\rVert$ | median $\lVert\bar Q_t\rVert$ | saturated |
|---|---|---|---|---|
| 16 | 214 ± 20 | 53.5 ± 4 | 20.7 ± 2 | 0.00234 ± 0.006 |
| 64 | 378 ± 36 | 47.4 ± 4 | 32.1 ± 4 | 0.0852 ± 0.04 |
| 256 | 578 ± 87 | 36.2 ± 6 | 15.9 ± 11 | 0.342 ± 0.07 |
| 1024 | 804 ± 136 | 25.1 ± 4 | 0.518 ± 0.8 | 0.62 ± 0.05 |

## B. Temperature

`experiments/temperature_analysis.py`: $P = \mathrm{softmax}(QK^\top / (\tau \sqrt{d_k}))$, $d_k = 64$, otherwise as above, 20
replicates.

| $\tau$ | entropy | max. weight | mean Jacobian norm | $\lVert\bar Z\rVert$ | $\lVert\bar Z\rVert/\tau$ | $\lVert\bar Q\rVert$ | $\lVert\bar V\rVert$ | median $\lVert\bar Q_t\rVert$ | saturated |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.442 ± 0.05 | 0.836 ± 0.02 | 0.178 ± 0.02 | 15.7 ± 2 | 157 ± 22 | 155 ± 24 | 56.5 ± 1 | 4.4 ± 1 | 0.289 ± 0.04 |
| 0.25 | 1.31 ± 0.06 | 0.597 ± 0.02 | 0.29 ± 0.009 | 19.3 ± 1 | 77.4 ± 6 | 76.5 ± 6 | 43.8 ± 2 | 6.79 ± 0.6 | 0.0297 ± 0.03 |
| 0.5 | 2.63 ± 0.07 | 0.308 ± 0.02 | 0.279 ± 0.005 | 17.6 ± 1 | 35.2 ± 2 | 34.8 ± 2 | 26.2 ± 1 | 3.64 ± 0.3 | 0 |
| 1 | 3.68 ± 0.03 | 0.11 ± 0.007 | 0.184 ± 0.004 | 11.7 ± 0.4 | 11.7 ± 0.4 | 11.7 ± 0.5 | 12.7 ± 0.7 | 1.33 ± 0.05 | 0 |
| 2 | 4.04 ± 0.006 | 0.0461 ± 0.002 | 0.139 ± 8.7e-4 | 8.89 ± 0.2 | 4.44 ± 0.09 | 4.45 ± 0.1 | 8.87 ± 0.6 | 0.537 ± 0.02 | 0 |
| 4 | 4.13 ± 0.001 | 0.0275 ± 4.9e-4 | 0.128 ± 1.8e-4 | 8.18 ± 0.2 | 2.04 ± 0.04 | 2.05 ± 0.05 | 8.03 ± 0.7 | 0.25 ± 0.007 | 0 |
| 8 | 4.15 ± 3.4e-4 | 0.0209 ± 1.8e-4 | 0.125 ± 4.1e-5 | 8.01 ± 0.2 | 1 ± 0.02 | 1 ± 0.03 | 7.83 ± 0.7 | 0.123 ± 0.004 | 0 |

* **Sharpness.** The entropy rises from 0.44 to 4.15, close to $\ln 64 = 4.16$. The largest weight falls from 0.84 to 0.02.
* **Two score gradients.** $\bar Z$ belongs to the softmax input after division by $\tau$ and stays within a factor of 2.5. The
  gradient of the logits before division is $\bar Z / \tau$. It reaches $Q$ and $K$ and varies by a factor of 157.
* **Large $\tau$.** The weights become uniform, $J \to (I - \mathbf 1 \mathbf 1^\top/n)/n$, and
  $\lVert \bar Z \rVert \to \sqrt{d_v T (n-1)}/n = 7.94$ (measured 8.01). The gradients of $Q$ and $K$ then decay as $1/\tau$
  although no query is saturated. Small gradients have two distinct causes: saturation, and insensitivity of
  the scores to $Q$ and $K$.
* **Small $\tau$.** The total norm is largest at $\tau = 0.1$, but 29 % of the queries are saturated and the median query
  gradient is below its maximum at $\tau = 0.25$. As in experiment A, total and typical gradient behave differently.

## C. Sequence length

`experiments/sequence_gradient_analysis.py`: a multi-head layer ($d = 64$, $h = 4$) on independent standard normal tokens, 10
replicates; the weights of a replicate are the same for all lengths. *Total* is the norm of the gradient of the whole
array, *per token* is the total divided by $\sqrt T$, the root mean square norm of a token.

The loss sums over all positions. A loss averaged over positions divides every gradient in the tables by $T$. Whether
"gradients grow with length" depends on this choice, so it must be stated.

**Without mask**

| $T$ | total $X$ | total $Q$ | total $K$ | total $V$ | per token $X$ | per token $Q$ | per token $K$ | per token $V$ | $\bar W_Q$ | $\bar W_V$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 19 ± 0.9 | 10.7 ± 0.8 | 10.3 ± 0.7 | 11.8 ± 0.8 | 4.76 ± 0.2 | 2.67 ± 0.2 | 2.58 ± 0.2 | 2.95 ± 0.2 | 85.6 ± 7 | 97.7 ± 9 |
| 32 | 20.2 ± 0.8 | 11.5 ± 0.5 | 11 ± 0.7 | 12.4 ± 0.5 | 3.58 ± 0.2 | 2.04 ± 0.09 | 1.94 ± 0.1 | 2.19 ± 0.08 | 91.7 ± 5 | 107 ± 4 |
| 64 | 22.8 ± 1 | 14.4 ± 0.8 | 12.2 ± 0.6 | 12.5 ± 0.8 | 2.85 ± 0.1 | 1.8 ± 0.1 | 1.53 ± 0.07 | 1.57 ± 0.1 | 117 ± 7 | 118 ± 8 |
| 128 | 25.4 ± 1 | 17 ± 0.7 | 13.3 ± 0.7 | 13 ± 0.8 | 2.24 ± 0.1 | 1.5 ± 0.06 | 1.17 ± 0.06 | 1.15 ± 0.07 | 135 ± 5 | 136 ± 5 |
| 256 | 28.7 ± 1 | 20.7 ± 0.7 | 14 ± 0.6 | 13.5 ± 0.8 | 1.79 ± 0.07 | 1.3 ± 0.05 | 0.876 ± 0.03 | 0.845 ± 0.05 | 166 ± 6 | 166 ± 7 |
| 512 | 33.5 ± 0.9 | 26.6 ± 0.6 | 14.4 ± 0.5 | 13.3 ± 0.5 | 1.48 ± 0.04 | 1.17 ± 0.02 | 0.637 ± 0.02 | 0.589 ± 0.02 | 213 ± 5 | 211 ± 7 |
| 1024 | 40.4 ± 1 | 34.6 ± 0.6 | 14.7 ± 0.5 | 13.7 ± 0.4 | 1.26 ± 0.04 | 1.08 ± 0.02 | 0.46 ± 0.01 | 0.428 ± 0.01 | 274 ± 7 | 280 ± 8 |

* The total input gradient grows by a factor of 2.1 for 64 times as many tokens; the gradient per token *falls* by 3.8.
* $\lVert \bar V \rVert$ and $\lVert \bar K \rVert$ level off in total. Every query distributes its gradient over about $T$ keys with weights near
  $1/T$ and random signs, so each key receives $\sqrt T \cdot 1/T$.
* $\lVert \bar Q \rVert$ does not level off. By the covariance form
  $\bar Q_t = s\,\mathrm{Cov}_{P_t}(K, V) G_t$ (see [backward_derivations.md](backward_derivations.md#scaled-dot-product-attention)), a
  query gradient vanishes for long sequences only if keys and values are uncorrelated. Here both are projections of the
  same tokens, their covariance converges to a nonzero matrix, and the norm per query approaches a constant.
* Gradients of the weight matrices are sums over positions and grow with $T$.

**Causal mask**

| $T$ | total $X$ | total $V$ | per token $X$ | per token $V$ | effective share $X$ | effective share $V$ | first quarter $X$ | first quarter $K$ | first quarter $V$ |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 24.2 ± 1 | 17.7 ± 1 | 6.05 ± 0.4 | 4.42 ± 0.3 | 0.553 ± 0.07 | 0.335 ± 0.05 | 0.554 ± 0.04 | 0.505 ± 0.08 | 0.726 ± 0.03 |
| 32 | 28.1 ± 2 | 20.1 ± 0.5 | 4.97 ± 0.3 | 3.56 ± 0.08 | 0.386 ± 0.07 | 0.211 ± 0.03 | 0.629 ± 0.05 | 0.657 ± 0.04 | 0.774 ± 0.02 |
| 64 | 34.6 ± 2 | 22.6 ± 2 | 4.33 ± 0.2 | 2.82 ± 0.2 | 0.331 ± 0.05 | 0.17 ± 0.03 | 0.672 ± 0.04 | 0.741 ± 0.04 | 0.812 ± 0.04 |
| 128 | 39.8 ± 1 | 25.1 ± 1 | 3.52 ± 0.1 | 2.22 ± 0.1 | 0.269 ± 0.05 | 0.124 ± 0.03 | 0.672 ± 0.04 | 0.75 ± 0.05 | 0.831 ± 0.02 |
| 256 | 45 ± 2 | 27.4 ± 2 | 2.81 ± 0.1 | 1.71 ± 0.1 | 0.216 ± 0.03 | 0.0834 ± 0.02 | 0.678 ± 0.03 | 0.776 ± 0.05 | 0.853 ± 0.02 |
| 512 | 52 ± 2 | 29.4 ± 2 | 2.3 ± 0.07 | 1.3 ± 0.07 | 0.195 ± 0.03 | 0.0536 ± 0.01 | 0.66 ± 0.02 | 0.801 ± 0.02 | 0.867 ± 0.02 |
| 1024 | 59.6 ± 2 | 31.8 ± 1 | 1.86 ± 0.05 | 0.993 ± 0.04 | 0.145 ± 0.03 | 0.0296 ± 0.007 | 0.636 ± 0.01 | 0.825 ± 0.01 | 0.877 ± 0.01 |

*Effective share* is the participation ratio of the token norms divided by $T$ (one if all tokens receive equal
gradients). *First quarter* is the share of the squared norm that falls on the first $T/4$ positions (0.25 if uniform; it is
0.24 to 0.26 for $X$ and $V$ without a mask for $T \ge 128$).

* A causal mask concentrates gradients on early tokens. An early token is visible to more queries, and it carries a large
  weight in the short prefixes at the beginning. For uniform weights $\mathbb E\lVert \bar V_s \rVert^2 \propto \sum_{t \ge s} t^{-2}$, which is
  approximately $1/s - 1/T$.
* The imbalance grows with length: at $T = 1024$ the first quarter receives 88 % of the squared value gradient, and it
  is spread over effectively 3 % of the tokens. This is a property of the mask with random weights, not of any data.

## D. Heads

`experiments/head_gradient_analysis.py`: causal layers with $d = 128$, $h = 8$, $T = 64$, 20 replicates. The matrices of the heads are
mixtures of individual and common random matrices with mixing factor $\rho$. In the condition *attention* only $W_Q$ and $W_K$ share
a common part, in *all* also $W_V$ and $W_O$. In the *graded* conditions $\rho$ rises from 0 to 1 over the heads. The table shows mean
cosine similarities over pairs of heads. Similarities of gradients are signed.

| Condition | $\rho$ | weights | $\bar Z$ | $\bar W_Q$ | $\bar W_V$ | eff. heads, weights | eff. heads, $\bar W_Q$ | pair correlation, $\bar Z$ |
|---|---|---|---|---|---|---|---|---|
| independent | 0 | 0.59 ± 0.01 | 1.3e-4 ± 0.01 | -0.0013 ± 0.008 | 0.0016 ± 0.02 | 3.86 ± 0.1 | 7.95 ± 0.02 | -0.011 ± 0.2 |
| attention | 0.5 | 0.6 ± 0.01 | -0.0011 ± 0.01 | -6.1e-4 ± 0.006 | 0.0024 ± 0.02 | 3.71 ± 0.1 | 7.94 ± 0.01 | -0.00327 ± 0.2 |
| attention | 0.9 | 0.83 ± 0.01 | -3.4e-4 ± 0.01 | -0.0016 ± 0.01 | 0.0035 ± 0.02 | 2.03 ± 0.07 | 7.85 ± 0.04 | -0.0394 ± 0.2 |
| attention | 1 | 1 | -9.1e-4 ± 0.01 | -9.2e-4 ± 0.02 | 0.0037 ± 0.03 | 1 | 7.71 ± 0.1 | undefined |
| all | 0.5 | 0.6 ± 0.01 | 0.039 ± 0.01 | 0.0085 ± 0.007 | 0.14 ± 0.05 | 3.71 ± 0.1 | 7.93 ± 0.02 | -0.0179 ± 0.2 |
| all | 0.9 | 0.83 ± 0.01 | 0.53 ± 0.02 | 0.43 ± 0.03 | 0.65 ± 0.04 | 2.03 ± 0.07 | 5.25 ± 0.3 | 0.108 ± 0.3 |
| all | 1 | 1 | 1 | 1 | 1 | 1 | 1 | undefined |
| graded_attention | 0 to 1 | 0.62 ± 0.01 | -4.0e-4 ± 0.01 | -0.0029 ± 0.007 | 0.0019 ± 0.02 | 3.46 ± 0.1 | 7.94 ± 0.02 | -0.0266 ± 0.2 |
| graded_all | 0 to 1 | 0.62 ± 0.01 | 0.081 ± 0.01 | 0.045 ± 0.01 | 0.14 ± 0.04 | 3.46 ± 0.1 | 7.54 ± 0.08 | 0.836 ± 0.04 |

*Pair correlation* is the correlation, over the 28 pairs of a layer, between the similarity of attention weights and that of score
gradients. Similarities of every pair are stored in `head_gradient_pairs.csv`.

* **Similar attention does not imply similar gradients.** With identical $W_Q$ and $W_K$ all heads have identical attention weights
  (similarity 1, one effective head), yet the similarity of their gradients is zero within the scatter. The gradient
  $\bar P^{(i)} = G W_O^{(i)\top} V^{(i)\top}$ depends on the values and output weights of the head, which differ. Redundancy of attention maps is
  not evidence of redundant learning signals.
* **Similar gradients require similar values and outputs as well.** If all matrices are mixed, gradient similarity rises, more slowly
  than the similarity of the weights: at $\rho = 0.5$ it is 0.04 for the scores.
* **The correlation has a common cause.** In *graded_all* the pair correlation is high (0.84); in *graded_attention*, where the
  attention weights are just as graded, it is absent. What correlates the two is the shared parameters, not the attention weights
  themselves.
* Attention weights of independent random heads already have a similarity of 0.59, because they are non-negative and share the
  causal mask. Similarity values need this baseline.
* **Distribution.** Gradient norms are nearly equal across random heads (effectively 7.6 of 8 heads for $\bar W_Q$). The entries of
  $\bar Z$ are heavy-tailed, with a kurtosis of about 40 (normal: 3). Attention entropy (2.79) and effective rank (30) do not
  differ between the conditions, since every single head has the same distribution.

## E. Accumulation in shared KV heads

`experiments/shared_kv_gradients.py`: head dimension 16, $d = 128$, $T = 64$, 20 replicates. All projections have unit-variance outputs for every
$g$. *Accumulation* is the norm of the gradient of a shared KV head divided by the root mean square norm of its $r = h/g$ contributions.
Every layer is compared with a multi-head layer whose KV heads are explicit copies. Both compute the same function.

| $h$ | $g$ | $r$ | $\sqrt r$ | accumulation $K$ | accumulation $V$ | mean cosine $V$ | accumulation $K$, identical heads | $\lVert\bar K_j\rVert$ | $\lVert\bar W_K\rVert$ | same, copied KV heads | $\lVert\bar W_K\rVert$, identical heads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 2 | 1.41 | 1.44 ± 0.05 | 1.45 ± 0.06 | 0.053 ± 0.09 | 2 | 9.03 ± 0.8 | 112 ± 11 | 110 ± 9.8 | 148 ± 16 |
| 4 | 1 | 4 | 2.00 | 1.99 ± 0.07 | 1.96 ± 0.1 | -0.011 ± 0.05 | 4 | 12.5 ± 0.9 | 154 ± 12 | 155 ± 10 | 317 ± 37 |
| 4 | 2 | 2 | 1.41 | 1.41 ± 0.03 | 1.4 ± 0.06 | -0.019 ± 0.09 | 2 | 8.69 ± 0.4 | 153 ± 9 | 153 ± 8 | 215 ± 15 |
| 8 | 1 | 8 | 2.83 | 2.78 ± 0.1 | 2.82 ± 0.2 | 7.8e-5 ± 0.02 | 8 | 16.9 ± 0.9 | 210 ± 12 | 213 ± 10 | 618 ± 75 |
| 8 | 2 | 4 | 2.00 | 1.99 ± 0.04 | 1.98 ± 0.08 | -0.006 ± 0.03 | 4 | 12.3 ± 0.8 | 215 ± 15 | 216 ± 13 | 440 ± 30 |
| 8 | 4 | 2 | 1.41 | 1.41 ± 0.02 | 1.42 ± 0.03 | 0.013 ± 0.04 | 2 | 8.76 ± 0.5 | 218 ± 13 | 218 ± 12 | 309 ± 25 |
| 16 | 1 | 16 | 4.00 | 4.02 ± 0.1 | 3.94 ± 0.4 | -0.0012 ± 0.01 | 16 | 24.6 ± 2 | 308 ± 22 | 305 ± 20 | 1,176 ± 157 |
| 16 | 2 | 8 | 2.83 | 2.82 ± 0.09 | 2.84 ± 0.1 | 0.0015 ± 0.01 | 8 | 17.3 ± 1 | 305 ± 21 | 305 ± 16 | 835 ± 56 |
| 16 | 4 | 4 | 2.00 | 2 ± 0.03 | 1.97 ± 0.05 | -0.0066 ± 0.02 | 4 | 12.2 ± 0.7 | 303 ± 19 | 303 ± 17 | 613 ± 46 |
| 16 | 8 | 2 | 1.41 | 1.41 ± 0.01 | 1.41 ± 0.03 | -0.0075 ± 0.04 | 2 | 8.7 ± 0.4 | 307 ± 16 | 307 ± 16 | 427 ± 18 |

* For $r$ contributions of equal norm with mean cosine $c$, the norm of the sum is $\sqrt{r(1 + (r-1)c)}$ times that of one contribution.
* **Independent query heads**: contributions are uncorrelated and accumulate like $\sqrt r$.
* **Identical query heads** (equal $W_Q$ and $W_O$ blocks within a group): contributions are equal and accumulate like $r$. These are
  the two extremes for non-negative correlation. Two pretrained models lie at or slightly below $\sqrt r$, see
  [pretrained_model_analysis.md](pretrained_model_analysis.md#gradients).
* For independent heads the norm of the whole gradient of $W_K$ does not depend on $g$ (about 305 for $h = 16$): fewer heads with larger
  gradients. The same total is spread over fewer parameters, so the gradient per parameter grows like $\sqrt r$.
* The gradients of $W_Q$ equal those of the copied layer. Sharing changes only what happens to the KV gradients. After one gradient step
  the two layers differ, because the copies are updated separately.
