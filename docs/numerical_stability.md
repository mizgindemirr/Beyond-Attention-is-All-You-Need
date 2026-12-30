# Numerical Stability

## Dtype policy

| Input | Accumulation | Output |
|---|---|---|
| float16 | float32 | float16, rounded once |
| float32 | float32 | float32 |
| float64 | float64 | float64 |

* All floating-point operands of a call must share one dtype. Mixed, integer, complex and
  extended-precision inputs raise `TypeError`. The conversions in the table are the only ones.
* `dot_product_scores` returns float32 for float16 inputs, because scores can exceed the
  float16 maximum of 65504.
* For float16, the attention output is computed from the unrounded float32 weights.
* Layers round after each stage: projected float16 queries, keys and values are rounded to
  float16 before attention. `MultiHeadAttention` additionally rounds the concatenated heads and
  the result of the output projection.
* Weights are sampled in float64 and rounded to the requested dtype.

## Softmax

The textbook formula overflows once a logit exceeds $\ln(x_{max})$, which is 11.1 in float16,
88.7 in float32 and 709.8 in float64, and becomes $0/0$ if all logits are very negative.
Subtracting the maximum over the unmasked entries removes both failures:

* every exponent is at most zero, so `exp` cannot overflow;
* the maximum contributes $e^0 = 1$, so the denominator is at least one;
* if the subtraction itself overflows, as for $x_{max} - (-x_{max})$, the result is
  $-\infty$ and its exponential is the correct limit zero;
* entries far below the maximum underflow to zero, with an absolute error below the smallest
  subnormal number.

## Contract for special cases

| Situation | Behaviour |
|---|---|
| All keys masked, or $S = 0$ | zero weights and zero attention output; a multi-head layer with an output bias returns that bias |
| NaN or infinity in `query`, `key`, `value` or a projection input | `ValueError`, even at masked positions |
| NaN or $+\infty$ among unmasked `softmax` logits | `ValueError` |
| Masked `softmax` logits | ignored, any value is allowed |
| $-\infty$ among `softmax` logits | equivalent to a masked entry |
| Finite inputs whose unmasked *scaled* score overflows the accumulation dtype | `FloatingPointError` |
| Finite inputs for which only the unscaled product $QK^\top$ overflows | correct result; factors below one are applied to $Q$ before the product |
| Values close to the largest finite number | correct result; the output is limited to the finite range, because a convex combination cannot exceed it |
| Finite inputs whose projection is not representable in the output dtype | `FloatingPointError` |
| Mask that is not boolean | `TypeError` |
| Incompatible shapes, or a mask that would enlarge the scores | `ValueError` |

Non-finite operands are rejected at masked positions as well, because $0 \cdot \text{NaN}$ is
NaN and would contaminate the matrix product. Padding must therefore contain finite values;
their magnitude does not influence the output.

The zero result for a fully masked row is a convention. It keeps later computations finite,
but such a row is not a probability distribution.

## Error analysis

Let $u$ be the unit roundoff, $\varepsilon = 2u$, and
$\kappa_t = s \max_j \sum_i |q_{ti} k_{ji}|$. A computed score has an absolute error of
roughly $\varepsilon \kappa_t$. Softmax converts an *absolute* error of its input into a
*relative* error of its output, once through the numerator and once through the denominator.
To first order,

$$
|\Delta y| \lesssim 2 \varepsilon (1 + \kappa_t) \, (W |V|).
$$

The estimate assumes the usual partial cancellation of rounding errors; the worst case has an
additional factor of order $d_k$. Since $\kappa_t$ is proportional to $s$, scaling by
$1/\sqrt{d_k}$ also reduces the error amplification by $\sqrt{d_k}$. The tests use this
expression as their tolerance.

### Measured errors

Maximum absolute error over 10 random problems with $T = 4$, $S = 16$, $d_k = 64$,
$d_v = 4$ against a 50-digit decimal evaluation of the same float16-representable inputs.
Produced by `experiments/numerical_error.py`.

| Dtype | Output, scaled | Output, unscaled | Weights, scaled | Weights, unscaled |
|---|---|---|---|---|
| float16 | 2.90e-04 (0.30 ε) | 4.52e-04 (0.46 ε) | 1.65e-04 (0.17 ε) | 2.43e-04 (0.25 ε) |
| float32 | 1.27e-07 (1.07 ε) | 5.38e-07 (4.51 ε) | 8.04e-08 (0.68 ε) | 3.26e-07 (2.73 ε) |
| float64 | 1.34e-16 (0.60 ε) | 7.22e-16 (3.25 ε) | 4.64e-17 (0.21 ε) | 2.43e-16 (1.09 ε) |

The float16 errors consist almost entirely of the final rounding, which float32 accumulation
is meant to achieve.

## Gradients

The backward passes in `attention.backward` follow the same policy:

* The upstream gradient must have the shape and dtype of the output. NaN and infinite values raise `ValueError`; another dtype
  raises `TypeError`, another shape `ValueError`.
* float16 gradients are accumulated in float32 **through the whole layer** and rounded once per returned array. No intermediate
  gradient is rounded, unlike in the forward pass, whose stages are rounded because their results are values of the
  model. The context stores the float32 weights from before rounding, so $\bar V$ and $\bar Z$ do not suffer from weights rounded
  to zero.
* **Overflow** of a returned gradient raises `FloatingPointError`. In float16 this happens above 65504 and is likely for weight
  gradients, which are sums over all tokens.
* **Underflow** is silent: gradients below about $3 \cdot 10^{-8}$ become zero in float16 (subnormal numbers lose digits below
  $6 \cdot 10^{-5}$). Averaging a loss over many tokens easily produces such values. Callers that need them should use a larger upstream
  gradient and divide the result in float32 (loss scaling), or compute in float32. The package does not do this implicitly.
* Fully masked rows, padded keys and masked scores have exactly zero gradient. An upstream gradient at a fully masked
  row has no effect except on an output bias.
* The softmax derivative keeps its relative accuracy for nearly one-hot weights; see
  [backward_derivations.md](backward_derivations.md#softmax). This does not hold for the blockwise backward pass, whose error is small in
  absolute terms only; see [memory_efficient_backward.md](memory_efficient_backward.md#accuracy-for-saturated-weights).

Measured gradient errors of all dtypes are listed in [gradient_validation.md](gradient_validation.md#precision).

Key/value caches may use a narrower dtype than the layer. Every key and value is then rounded once when it is stored, with `FloatingPointError` on overflow, and attention accumulates in the
precision of the layer. Measured errors, and the failure of accumulation in float16, are in [cache_benchmark_results.md](cache_benchmark_results.md#precision).

Online softmax and blockwise attention follow the same contract. Their special cases, such as fully masked blocks, are listed in
[online_softmax.md](online_softmax.md#special-cases).

## Limitations

* float32 accumulates in float32. Summation is NumPy's, which is pairwise only along the
  contiguous axis; compensated summation is not used. The final product with $V$ is evaluated by
  BLAS, whose error grows with $S$: averaging $10^7$ equal float32 values was off by 0.16 %.
* Rows of float16 weights sum to one only up to rounding, and weights below about 3e-8 become
  zero.
* Results are bitwise repeatable for the same environment and shapes. Different BLAS
  libraries, CPUs or batch shapes may change the last bits.
