# Attention Head Analysis

`attention.analysis` computes descriptive statistics of attention weights $(\ldots, h, T, S)$. It is
also applied to pretrained models in [head_specialization.md](head_specialization.md). **The values on this
page are baselines of synthetic patterns and random weights and no evidence about trained models.**

## Definitions

Let $A_i \in \mathbb{R}^{T \times S}$ be the weights of head $i$ and $p$ one of its rows. All
logarithms are natural.

| Function | Definition | Range |
|---|---|---|
| `row_entropy`, `head_entropy` | $H(p) = -\sum_s p_s \ln p_s$, averaged over queries | $[0, \ln S]$ |
| `normalized_head_entropy` | $H(p) / \ln n$ with $n$ the number of admissible keys of the query; 0 if $n = 1$ | $[0, 1]$ |
| `head_cosine_similarity` | $C_{ij} = \langle A_i, A_j \rangle_F / (\lVert A_i \rVert_F \lVert A_j \rVert_F)$ | $[0, 1]$ |
| `head_divergence` | Jensen-Shannon divergence $H(\frac{p+q}{2}) - \frac{H(p) + H(q)}{2}$ of corresponding rows, averaged over queries | $[0, \ln 2]$ |
| `effective_rank` | $\exp(-\sum_k q_k \ln q_k)$, $q_k = \sigma_k / \sum_l \sigma_l$, with singular values $\sigma$ of $A_i$ | $[1, \min(T, S)]$ |
| `stable_rank` | $\lVert A_i \rVert_F^2 / \lVert A_i \rVert_2^2$ | $[1, \min(T, S)]$ |
| `head_redundancy` | mean and maximum of $C_{ij}$ over $j \ne i$, and the effective number of heads $\exp(-\sum_k \lambda_k \ln \lambda_k)$ with eigenvalues $\lambda$ of $C / h$ | $[0, 1]$, $[0, 1]$, $[1, h]$ |

The effective rank follows Roy and Vetterli (2007). The effective number of heads is the Vendi score
(Friedman and Dieng, 2022) with the cosine kernel. The Jensen-Shannon divergence is used instead of
the Kullback-Leibler divergence because it is symmetric and finite where one head has zero weight.

## Handling of masks

* Rows that are entirely zero, i.e. queries without admissible keys, are not distributions. They are
  ignored in averages; statistics of a head without any valid row are NaN.
* `query_mask` $(\ldots, T)$ excludes queries, typically padding. The rank functions have no such
  argument; pass `weights[..., valid, :]` instead.
* `normalized_head_entropy` needs the attention mask to count admissible keys. Without it, masked
  attention appears more concentrated than it is.
* Banded weights of the local sliding window can be used directly, except for the rank, which needs
  the dense layout produced by `band_to_dense`.
* Low-precision weights are converted to float64 and renormalised.

## Interpretation

* Cosine similarity of non-negative matrices is biased upwards: unrelated but diffuse heads are
  already similar. Compare it with the baseline of random weights, not with zero.
* A causal mask alone creates similarity, because all heads share the same support and the first rows
  have few admissible keys.
* Similar attention patterns do not imply redundant heads, since the value projections may differ.

## Baseline of random layers

`experiments/head_analysis.py`: $d = 256$, standard normal inputs, Glorot initialisation, float64, ten
independent layers per configuration. Base configuration: $h = g = 8$, $T = 128$, causal mask. Mean
over replicates; standard deviations are in `head_analysis_random.csv`.

| Configuration | Normalised entropy | Mean cosine | JSD | Effective heads | Effective rank |
|---|---|---|---|---|---|
| $h = 2$ | 0.872 | 0.553 | 0.187 | 1.70 of 2 | 61.3 |
| $h = 4$ | 0.872 | 0.549 | 0.188 | 2.74 of 4 | 60.3 |
| $h = 8$ (base) | 0.873 | 0.557 | 0.185 | 4.13 of 8 | 58.6 |
| $h = 16$ | 0.872 | 0.543 | 0.186 | 6.25 of 16 | 55.4 |
| $T = 32$ | 0.818 | 0.623 | 0.165 | 3.53 | 16.9 |
| $T = 512$ | 0.903 | 0.500 | 0.195 | 4.64 | 201.7 |
| No mask | 0.901 | 0.383 | 0.196 | 5.69 | 72.5 |
| Causal, last quarter padded | 0.865 | 0.572 | 0.181 | 4.00 | 45.1 |
| Causal sliding window, $w = 16$ | 0.842 | 0.528 | 0.173 | 4.39 | 84.0 |

* Independent random heads have a mean cosine similarity of about 0.55 under a causal mask. The
  effective number of heads is roughly half the actual number at $h = 8$, although no head is a copy
  of another.
* Entropy, similarity and divergence do not depend on the number of heads within the scatter, as
  expected for independently drawn heads.

### Effect of the number of KV heads

$h = 8$, $T = 128$, causal. "Glorot" is the plain initialisation; "matched" rescales the keys to the
variance they have in multi-head attention.

| $g$ | Entropy, Glorot | Entropy, matched | Mean cosine, Glorot | Mean cosine, matched |
|---|---|---|---|---|
| 8 | 3.433 ± 0.007 | – | 0.557 ± 0.012 | – |
| 4 | 3.296 ± 0.016 | 3.430 ± 0.013 | 0.472 ± 0.012 | 0.553 ± 0.012 |
| 2 | 3.195 ± 0.020 | 3.431 ± 0.013 | 0.420 ± 0.013 | 0.553 ± 0.012 |
| 1 | 3.125 ± 0.023 | 3.428 ± 0.014 | 0.394 ± 0.012 | 0.555 ± 0.011 |

With plain initialisation, layers with fewer KV heads seem to have sharper and more diverse heads. The
matched control removes the entire effect. It is caused by the Glorot limit, which depends on the
fan-out and gives the narrower $W_K$ a larger variance, and not by the sharing of keys. Comparisons of
randomly initialised architectures need such a control.

## Synthetic patterns

Head sets with known structure confirm the implementation (`head_analysis_synthetic.csv`, four heads,
$T = 32$): four identity matrices give 1 effective head and rank 32; four uniform matrices give entropy
$\ln 32$ and rank 1; four distinct permutations give 4 effective heads and a divergence of $\ln 2$; two
pairs of equal heads give 2 effective heads.

## References

* O. Roy, M. Vetterli. The effective rank: A measure of effective dimensionality. EUSIPCO, 2007.
* D. Friedman, A. B. Dieng. The Vendi Score: A Diversity Evaluation Metric for Machine Learning. 2022.
  arXiv:2210.02410.
