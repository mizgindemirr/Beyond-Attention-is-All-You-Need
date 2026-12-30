# Gradient Validation

Three independent checks support the derivatives:

1. **Finite differences** use the forward pass only.
2. **PyTorch autograd** differentiates a separate implementation written with elementary operations, and the native modules.
3. **Structural identities** that follow from the mathematics: loop evaluation with explicit Jacobians, limiting cases,
   accumulation over copies, local against dense windows, permutation, batching, masks.

## Finite differences

Every entry of every differentiable input and parameter is perturbed:

$$
\frac{\partial L}{\partial x_i} \approx \frac{L(x + h e_i) - L(x - h e_i)}{2h},
\qquad
\text{error} \approx \underbrace{\frac{h^2}{6} |L'''|}_{\text{truncation}} + \underbrace{\frac{\varepsilon |L|}{h}}_{\text{rounding}} .
$$

$L = \langle R, Y \rangle$ with fixed random $R$, evaluated in float64. The difference is divided by the *representable* distance of the two
points. Masks are not differentiated.

### Error measures

For the gradient $g$ and the reference $r$ (`compare_gradients`):

| Measure | Definition | Purpose |
|---|---|---|
| Max. absolute | $\max_i \lvert g_i - r_i \rvert$ | worst entry |
| Mean absolute | mean of $\lvert g_i - r_i \rvert$ | typical entry |
| Max. relative | $\max_i \lvert g_i - r_i \rvert / \max(\lvert g_i \rvert, \lvert r_i \rvert, 10^{-3} \max_j \lvert r_j \rvert)$ | errors in small entries |
| Normalised | $\lVert g - r \rVert / (\lVert g \rVert + \lVert r \rVert)$ | whole array |
| Cosine similarity | $\langle g, r \rangle / (\lVert g \rVert \lVert r \rVert)$ | direction; blind to a wrong scale |

The relative error alone is misleading: an entry whose true value is zero has a relative error of one for any deviation. The floor
prevents this for single entries. It cannot help if the *whole* gradient is zero, as for a key bias
([derivation](backward_derivations.md#projections)). These rows are marked `exactly_zero` in the CSV files, excluded from the summaries below
and tested by their absolute value (largest deviation at $h = 10^{-5}$: 5.3e-10).

### Results at $h = 10^{-5}$

Worst value over all variables of a mechanism, float64:

| Mechanism | Variables | Max. absolute | Max. relative | Mean absolute | Normalised | 1 - cosine |
|---|---|---|---|---|---|---|
| softmax | 1 | 1.2e-11 | 3.7e-08 | 2.1e-12 | 2.5e-11 | 0 |
| scaled dot-product | 3 | 3.0e-10 | 2.9e-08 | 7.6e-11 | 6.7e-11 | 0 |
| self (causal, padded) | 6 | 3.7e-10 | 5.5e-09 | 7.5e-11 | 5.9e-11 | 0 |
| cross | 7 | 2.5e-10 | 2.9e-08 | 5.3e-11 | 6.8e-11 | 0 |
| multi-head (causal, padded) | 8 | 4.9e-10 | 1.6e-08 | 1.7e-10 | 1.2e-10 | 0 |
| multi-head (cross) | 9 | 6.4e-10 | 1.1e-07 | 1.8e-10 | 3.3e-10 | 0 |
| grouped-query (causal, padded) | 8 | 1.1e-09 | 1.1e-07 | 3.2e-10 | 3.9e-10 | 0 |
| grouped-query (cross) | 9 | 8.3e-10 | 1.0e-08 | 1.6e-10 | 7.4e-11 | 0 |
| multi-query (causal, padded) | 8 | 1.4e-09 | 2.2e-08 | 4.0e-10 | 1.0e-10 | 0 |
| multi-query (cross) | 9 | 7.6e-10 | 2.2e-07 | 2.4e-10 | 2.1e-10 | 0 |
| sliding window (local, causal) | 8 | 5.9e-10 | 7.8e-08 | 1.7e-10 | 9.1e-11 | 0 |
| sliding window (dense, causal) | 8 | 5.5e-10 | 1.0e-07 | 1.6e-10 | 8.4e-11 | 0 |
| sliding window (local, bidirectional) | 8 | 6.7e-10 | 3.4e-08 | 2.2e-10 | 2.1e-10 | 0 |
| sliding window (dense, bidirectional) | 8 | 6.2e-10 | 1.1e-07 | 2.2e-10 | 2.1e-10 | 0 |

### Step size

Worst value over all mechanisms and variables:

| $h$ | Max. absolute | Max. relative | Mean absolute | Normalised | 1 - cosine |
|---|---|---|---|---|---|
| 1e-01 | 1.2e-01 | 7.9e-01 | 1.5e-02 | 5.5e-03 | 5e-05 |
| 1e-02 | 1.2e-03 | 8.0e-03 | 1.5e-04 | 5.7e-05 | 6e-09 |
| 1e-03 | 1.2e-05 | 8.0e-05 | 1.5e-06 | 5.7e-07 | 0 |
| 1e-04 | 1.2e-07 | 7.9e-07 | 1.5e-08 | 5.7e-09 | 0 |
| 1e-05 | 1.4e-09 | 2.2e-07 | 4.0e-10 | 3.9e-10 | 0 |
| 1e-06 | 9.2e-09 | 1.3e-06 | 3.9e-09 | 3.9e-09 | 0 |
| 1e-07 | 1.1e-07 | 1.9e-05 | 3.8e-08 | 4.3e-08 | 0 |
| 1e-08 | 1.4e-06 | 1.9e-04 | 3.7e-07 | 3.6e-07 | 0 |
| 1e-09 | 1.1e-05 | 1.1e-03 | 4.1e-06 | 3.6e-06 | 0 |
| 1e-10 | 1.2e-04 | 9.7e-03 | 4.5e-05 | 3.7e-05 | 3e-09 |
| 1e-11 | 1.1e-03 | 1.3e-01 | 4.0e-04 | 4.2e-04 | 3e-07 |

From $10^{-1}$ to $10^{-4}$ the error falls by 100 per decade: pure truncation, $\propto h^2$. Below $10^{-6}$ it rises by about ten per decade:
rounding, $\propto 1/h$. The minimum lies near $10^{-5}$, consistent with $h \approx \varepsilon^{1/3} = 6 \cdot 10^{-6}$. An error in the analytical gradient
would appear as a floor that does not fall with $h$; none is visible. The cosine similarity is $1 - 5 \cdot 10^{-5}$ even at $h = 0.1$, where
single entries are wrong by up to 79 %, which shows how little it proves on its own.

Produced by `python -m experiments.gradient_checking` (`gradient_checking.csv`).

## PyTorch autograd

`tests/test_backward_reference.py` compares with PyTorch 2.16.0 on CPU. Errors are measured relative to the largest entry of the reference
array, with a tolerance of $64\,\varepsilon$: gradient entries are sums of many products and can be small by cancellation. For the key bias, the scale
is that of the query bias.

| Comparison | float32, max. abs. | in $\varepsilon$ | float64, max. abs. | in $\varepsilon$ |
|---|---|---|---|---|
| Softmax | 1.2e-07 | 2.2 | 1.5e-16 | 2.0 |
| Softmax, logits of standard deviation 10 | 3.9e-07 | 10.4 | 3.6e-16 | 5.2 |
| Scaled dot-product attention, $T, S = 48, 96$ | 3.6e-07 | 4.4 | 7.8e-16 | 5.1 |
| Self-attention, causal, padded | 1.0e-06 | 2.1 | 1.8e-15 | 2.0 |
| Cross-attention | 6.0e-07 | 3.7 | 1.2e-15 | 10.1 |
| `nn.MultiheadAttention`, causal | 6.2e-06 | 4.0 | 1.2e-14 | 3.6 |
| `nn.MultiheadAttention`, cross | 7.6e-06 | 3.9 | 1.1e-14 | 4.8 |
| `nn.MultiheadAttention`, banded mask, against the local window | 6.7e-06 | 3.2 | 1.2e-14 | 3.6 |
| Grouped-query, `enable_gqa`, $g = 2, 4, 8$ | 1.5e-05 | 4.6 | 3.9e-14 | 4.5 |
| Multi-query, `enable_gqa`, $g = 1$ | 1.7e-05 | 4.1 | 3.1e-14 | 2.9 |
| Multi-query, cross, explicit expansion | 2.9e-06 | 8.7 | 3.6e-15 | 6.9 |

Every row covers the gradients of the inputs and of all parameters. The absolute differences are larger where the gradients are larger;
in units of $\varepsilon$ they do not exceed 10.4 anywhere. The largest value stems from the rounding of the reference: against a float64
evaluation, the float32 result of this package deviates by 0.8 $\varepsilon$ and that of PyTorch by 10.3 $\varepsilon$.

* **Fully masked queries.** PyTorch returns NaN for such rows. The composed reference computes them without a mask and multiplies
  by zero; the native modules are compared without empty rows.
* **PyTorch before 2.5** has no `enable_gqa`. `torch_grouped_attention` then expands KV heads with `repeat_interleave`, whose derivative is the
  sum over the copies. The fallback is tested by removing the argument artificially.

## Precision

Reference: the float64 gradient of the same problem, whose inputs are exactly representable in float16. Worst value over all
mechanisms and variables:

| Dtype | Max. absolute | Max. relative | Mean absolute | Normalised | 1 - cosine |
|---|---|---|---|---|---|
| float16 | 1.1e-02 | 9.2e-02 | 3.2e-03 | 9.0e-04 | 9e-07 |
| float32 | 3.9e-06 | 4.3e-05 | 7.8e-07 | 2.2e-07 | 0 |

Per mechanism, worst variable:

| Mechanism | float16, normalised | float32, normalised | float16, max. absolute | float32, max. absolute |
|---|---|---|---|---|
| softmax | 7.8e-05 | 3.3e-08 | 6.0e-05 | 2.8e-08 |
| scaled dot-product | 1.2e-04 | 6.9e-08 | 1.6e-03 | 7.2e-07 |
| self (causal, padded) | 2.7e-04 | 1.3e-07 | 2.7e-03 | 1.3e-06 |
| cross | 9.0e-04 | 1.1e-07 | 2.1e-03 | 5.4e-07 |
| multi-head (causal, padded) | 2.2e-04 | 8.8e-08 | 2.7e-03 | 1.5e-06 |
| multi-head (cross) | 3.5e-04 | 2.2e-07 | 5.8e-03 | 1.7e-06 |
| grouped-query (causal, padded) | 3.9e-04 | 1.2e-07 | 5.3e-03 | 2.0e-06 |
| grouped-query (cross) | 3.2e-04 | 8.6e-08 | 3.8e-03 | 1.4e-06 |
| multi-query (causal, padded) | 3.9e-04 | 1.2e-07 | 1.1e-02 | 3.9e-06 |
| multi-query (cross) | 6.9e-04 | 1.7e-07 | 7.4e-03 | 1.6e-06 |
| sliding window (local, causal) | 1.9e-04 | 6.9e-08 | 6.6e-03 | 3.3e-06 |
| sliding window (dense, causal) | 1.9e-04 | 6.5e-08 | 6.6e-03 | 3.3e-06 |
| sliding window (local, bidirectional) | 2.3e-04 | 8.1e-08 | 4.3e-03 | 1.2e-06 |
| sliding window (dense, bidirectional) | 2.3e-04 | 8.3e-08 | 4.3e-03 | 1.2e-06 |

* float32 errors are of the order of $\varepsilon = 1.2 \cdot 10^{-7}$.
* float16 errors are of the order of $\varepsilon = 9.8 \cdot 10^{-4}$. The backward pass rounds only its results. The remaining error stems from the
  forward pass, which rounds queries, keys, values and heads to float16; these rounded values enter the products.
* The maximum relative error of 9 % in float16 concerns entries much smaller than the largest one of the array.

Produced by `python -m experiments.gradient_checking` (`gradient_precision.csv`).

## Structural identities

| Identity | Test |
|---|---|
| Softmax products equal products with the explicit Jacobian; VJP and JVP are adjoint | `test_softmax_backward.py` |
| Attention gradients equal a loop evaluation with one Jacobian per query | `test_attention_backward.py` |
| $\bar Q_t = s\,\mathrm{Cov}_{P_t}(K, V) G_t$ | `test_attention_backward.py` |
| Broadcast operands receive the sum over explicit copies | `test_attention_backward.py` |
| Each head equals an independent single-head layer | `test_multi_head_backward.py` |
| Grouped-query with $g = h$ equals multi-head, with $g = 1$ multi-query attention | `test_grouped_query_backward.py` |
| Shared KV gradients equal the sum over a multi-head layer with copied KV heads | `test_grouped_query_backward.py` |
| Local equals dense sliding window, for all window types, masks and short sequences | `test_sliding_window_backward.py` |
| Masked scores, padded keys and future tokens have exactly zero gradient | all |
| Forward with context is bitwise equal to the ordinary call | all |

## Limits of the evidence

Finite differences verify small problems (sequence length up to 6 to 8). Larger ones are covered by PyTorch only. Neither check can detect an error
that is common to the definition of the forward pass and the reference.
