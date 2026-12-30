# Online Softmax

`attention/online_softmax.py` computes the normaliser of a softmax from logits that arrive in blocks.
This document derives the recurrence, defines the special cases and reports measured errors.

## Problem

The stable softmax of $x \in \mathbb{R}^n$ is

$$
p_i = \frac{e^{x_i - c}}{s}, \qquad c = \max_j x_j, \qquad s = \sum_j e^{x_j - c} .
$$

The sum depends on $c$, and $c$ is known only after all logits have been read. Evaluated literally, this
takes one pass for $c$, one for $s$ and one for $p$. Milakov and Gimelshein (2018) merge the first two.

## Recurrence

Let $c_b$ and $s_b$ be the maximum and the shifted sum of all logits in blocks $1, \dots, b$. The initial
state is $c_0 = -\infty$, $s_0 = 0$. For a block $x^{(b)}$:

$$
c_b = \max\bigl(c_{b-1}, \max_j x^{(b)}_j\bigr), \qquad
\alpha_b = e^{c_{b-1} - c_b}, \qquad
s_b = \alpha_b \, s_{b-1} + \sum_j e^{x^{(b)}_j - c_b} .
$$

**Proof.** Assume $s_{b-1} = \sum_{i} e^{x_i - c_{b-1}}$ over all earlier logits. Multiplication by
$\alpha_b$ gives $\sum_i e^{x_i - c_{b-1}} e^{c_{b-1} - c_b} = \sum_i e^{x_i - c_b}$. Adding the new terms
yields the sum over all logits, shifted by $c_b$. $\square$

The *rescaling factor* satisfies $0 \le \alpha_b \le 1$ and equals one unless the block contains a new
maximum. The same argument applies to any accumulated sum $o_b = \sum_i e^{x_i - c_b} v_i$:
$o_b = \alpha_b o_{b-1} + \sum_j e^{x^{(b)}_j - c_b} v^{(b)}_j$. This is what blockwise attention uses.

**Bounds.** All exponents are at most zero, so no exponential overflows. As soon as one logit is
admissible, the term of the maximum contributes one, hence $1 \le s_b \le n_b$ for $n_b$ logits.

**Log-sum-exp.** $\log \sum_i e^{x_i} = c_b + \log s_b$ holds after every block.

**Merging.** Two states of disjoint sets are combined by

$$
(c, s) \oplus (c', s') = \bigl(m, \; e^{c - m} s + e^{c' - m} s'\bigr), \qquad m = \max(c, c') .
$$

Both sides of the associative law equal the state of the union, so in exact arithmetic the operation
is associative and commutative. In floating-point arithmetic this holds up to rounding.

## Statistics are not probabilities

The state has two numbers per row, whatever $n$ is. The probabilities have $n$ numbers per row, and none of
them is known before the last block: a later block can increase both $c$ and $s$. Two operations have to
be distinguished.

| | Passes over the logits | Memory in addition to the logits |
|---|---|---|
| Normalisation statistics $(c, s)$, log-sum-exp | one | $O(1)$ per row |
| Weighted sum $\sum_i p_i v_i$ | one | $O(d_v)$ per row |
| All probabilities $p_i$ | two, `online_softmax_normalize` is the second | $O(n)$ per row if all are kept |

The second pass needs the logits again. They must have been stored or be recomputed. The forward pass of
attention needs only the weighted sum and hence one pass. The backward pass needs the probabilities and
recomputes them block by block; see [memory_efficient_backward.md](memory_efficient_backward.md).

## Special cases

| Case | Behaviour |
|---|---|
| Masked entry | treated as $-\infty$; the logit may hold any value, including NaN |
| Fully masked or empty block | $\max = -\infty$, so $c_b = c_{b-1}$, $\alpha_b = 1$, no terms: the state is unchanged bit by bit |
| No admissible logit so far | $c = -\infty$, $s = 0$. $\alpha$ is defined as one; $e^{-\infty - (-\infty)}$ would be NaN |
| First admissible logit after masked blocks | $\alpha = e^{-\infty} = 0$, applied to an empty sum |
| Row without any admissible logit | probabilities are zero, log-sum-exp is $-\infty$ |
| $x_j - c$ below the range of the dtype | $-\infty$, whose exponential 0 is the correct limit |
| Unmasked NaN or $+\infty$ | `ValueError` |

float16 logits are accumulated in float32, as everywhere in the package. float32 and float64 are
processed in their own precision.

## Rounding errors

A streamed sum carries out $B$ rescalings where a one-pass sum carries out none. A rescaling adds a
relative error of a few $\varepsilon$: from the subtraction $c_{b-1} - c_b$, which the exponential amplifies
by at most $|c_{b-1} - c_b|$, and from the multiplication. An error made in block $b$ is damped by all later
factors $\alpha \le 1$, relative to the new terms. In the worst case, logits in increasing order, the
error grows with the number of blocks but not faster than linearly.

`experiments/online_softmax_analysis.py` streams 8 rows of 64, 1024 and 16384 logits with standard deviations
1, 10 and 1000 in blocks of 1, 16, 256 and 4096. The reference sums the exponentials with `math.fsum`, which
does not accumulate rounding errors. Largest relative error of the log-sum-exp and largest absolute difference
of the probabilities from the one-pass `softmax`:

| dtype | Order | log-sum-exp, streamed | log-sum-exp, one pass | Probabilities, streamed |
|---|---|---|---|---|
| float16 | random | 4.5e-7 | 8.6e-8 | 9.5e-7 |
| float16 | increasing | 1.5e-6 | 8.1e-8 | 1.9e-6 |
| float16 | decreasing | 3.5e-7 | 6.0e-8 | 9.5e-7 |
| float32 | random | 4.5e-7 | 8.6e-8 | 1.5e-6 |
| float32 | increasing | 1.5e-6 | 8.1e-8 | 2.4e-7 |
| float32 | decreasing | 3.5e-7 | 6.0e-8 | 3.9e-6 |
| float64 | random | 1.0e-15 | 1.8e-16 | 2.1e-14 |
| float64 | increasing | 2.8e-15 | 1.7e-16 | 4.4e-16 |
| float64 | decreasing | 2.1e-15 | 1.7e-16 | 4.5e-14 |

The maximum itself is exact for every split. The accuracy does not depend on the way the stream is divided
beyond this small growth, and the tests require agreement for constant, irregular and single-element blocks.

## References

* M. Milakov, N. Gimelshein. Online normalizer calculation for softmax. 2018.
  [arXiv:1805.02867](https://arxiv.org/abs/1805.02867). Algorithm 3 is the recurrence above for blocks of
  one element; Section 3.1 defines the merge operation.
