# Backward Derivations

The backward passes in `attention.backward` are explicit formulas. This document derives them and
lists shapes, cost and numerical considerations. How they were verified is described in
[gradient_validation.md](gradient_validation.md).

## Conventions

* $L$ is a scalar loss. For an array $A$, $\bar A = \partial L / \partial A$ has the shape of $A$.
  $G = \bar Y$ is the *upstream gradient*, which the caller supplies.
* Differentials: if $dL = \langle \bar Y, dY \rangle = \mathrm{tr}(\bar Y^\top dY)$ and $dY$ is linear in
  $dA$, moving everything except $dA$ to the other side of the inner product gives $\bar A$.
* For $Y = AB$: $dL = \langle G, dA\,B \rangle + \langle G, A\,dB \rangle$, hence
  $\bar A = G B^\top$ and $\bar B = A^\top G$.
* $T$ queries, $S$ keys, batch size $B$, $h$ query heads, $g$ KV heads, window width $W$ (left reach +
  right reach + 1). $s$ is the score multiplier, $1/\sqrt{d_k}$ by default.
* Costs count multiplications and additions. Leading batch axes are independent.

## Summary

| Operation | Forward | Backward | Time, backward | Extra memory, backward |
|---|---|---|---|---|
| Softmax | $p = \mathrm{softmax}(z)$ | $\bar z = p \odot (\bar p - \langle p, \bar p \rangle)$ | $O(n)$ per row | $O(n)$ |
| Scores | $Z = s\,QK^\top$ | $\bar Q = s\,\bar Z K$, $\bar K = s\,\bar Z^\top Q$ | $O(BTSd_k)$ | $O(B(T+S)d_k)$ |
| Weighted sum | $Y = PV$ | $\bar V = P^\top G$, $\bar P = G V^\top$ | $O(BTSd_v)$ | $O(BTS)$ |
| Projection | $Y = XW + b$ | $\bar X = GW^\top$, $\bar W = X^\top G$, $\bar b = \sum G$ | $O(BTd_{in}d_{out})$ | $O(BTd_{in} + d_{in}d_{out})$ |
| Shared KV heads | $K_j$ used by $r$ heads | $\bar K_j = \sum_{i \in j} \bar K^{(i)}$ | as unshared | $O(BgSd_k)$ |
| Local window | band of width $W$ | sums over the transposed band | $O(BTW(d_k+d_v))$ | $O(BTW + B(T+W)(d_k+d_v))$ |

A matrix product has one product in the forward and two in the backward pass. The backward pass of a
layer therefore needs about twice the operations of the forward pass. Measured ratios are given in
[computational_complexity.md](computational_complexity.md#backward-pass).

## Softmax

**Forward.** $p_i = e^{z_i} / \sum_j e^{z_j}$, with the sum over admissible entries.

**Jacobian.** From $\ln p_i = z_i - \ln \sum_j e^{z_j}$ follows
$\partial \ln p_i / \partial z_j = \delta_{ij} - p_j$, and therefore

$$
J_{ij} = \frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j), \qquad
J = \mathrm{diag}(p) - p p^\top .
$$

$J$ is symmetric and positive semidefinite, and $J \mathbf 1 = 0$: a constant added to all logits has no
effect. The columns sum to zero as well, because probabilities keep their sum.

**Products.** For a tangent $u$ the Jacobian-vector product is
$J u = p \odot (u - \langle p, u \rangle)$. The vector-Jacobian product $J^\top \bar p$ is the same
expression because $J = J^\top$; `softmax_jvp` and `softmax_backward` share one kernel. It takes $O(n)$
time and memory per row instead of $O(n^2)$. `softmax_jacobian` builds $J$ explicitly and is meant for
small verifications only.

**Mask.** A masked logit is not an input of the function, and $p_i = 0$ there. The factor $p$ makes row
and column $i$ of $J$ vanish: $\bar z_i = 0$, and $\bar p_i$ does not influence other entries. The mask is
therefore not needed in the backward pass. A fully masked row has $p = 0$ by convention, a constant, so
its gradient is zero.

**Numerics.** If $p$ is close to one-hot with peak $m$, $\bar p_m - \langle p, \bar p \rangle$ is a
difference of nearly equal numbers, and its relative error grows without bound. Since $J \mathbf 1 = 0$,
$\bar p$ may be shifted by any constant. The implementation subtracts $\bar p_m$ first. The term of the peak
is then exactly zero, $\langle p, u \rangle$ contains only the small remaining probabilities, and the
result keeps its relative accuracy: for $z = (0, -300)$ it agrees with a 50-digit evaluation to
$10^{-13}$, although $1 - p_m \approx 10^{-130}$ is far below the resolution of float64.

## Scaled dot-product attention

**Forward.** $Z = s\,QK^\top$, $P = \mathrm{softmax}(Z)$ over the admissible keys, $Y = PV$, with shapes
$Q\,(T, d_k)$, $K\,(S, d_k)$, $V\,(S, d_v)$, $Z, P\,(T, S)$, $Y\,(T, d_v)$.

**Backward.** With $G$ of shape $(T, d_v)$:

$$
\begin{aligned}
\bar V &= P^\top G & (S, d_v) \\
\bar P &= G V^\top & (T, S) \\
\bar Z_t &= J(P_t)\, \bar P_t = P_t \odot (\bar P_t - \langle P_t, \bar P_t \rangle) & (T, S) \\
\bar Q &= s\, \bar Z K & (T, d_k) \\
\bar K &= s\, \bar Z^\top Q & (S, d_k)
\end{aligned}
$$

`scores` in the result is the gradient of the scaled scores $Z$, the input of softmax.
`weights` is $\bar P$ with $P$ regarded as a free variable. It is generally nonzero at masked positions,
where $P$ is a constant; the gradient is stopped by the softmax derivative.

**Covariance form.** Substituting $\bar Z_{ts} = P_{ts} (V_s - Y_t) \cdot G_t$ into $\bar Q$ gives

$$
\bar Q_t = s \sum_s P_{ts} K_s (V_s - Y_t)^\top G_t = s \, \mathrm{Cov}_{P_t}(K, V)\, G_t .
$$

A query receives a gradient only as far as keys and values vary together under its attention
distribution. The gradient vanishes for a one-hot distribution and if all attended values agree.

**Context.** The backward pass needs values of the forward pass. `AttentionContext` stores the minimum:

| Tensor | Needed for | Size | Copy? |
|---|---|---|---|
| $Q$ | $\bar K$ | $BTd_k$ | reference to the argument |
| $K$ | $\bar Q$ | $BSd_k$ | reference |
| $V$ | $\bar P$ | $BSd_v$ | reference |
| $P$, unrounded | $\bar V$, $\bar Z$ | $BTS$ | the returned weights; a separate float32 array for float16 |
| $s$ | $\bar Q$, $\bar K$ | scalar | |

Neither $Z$, $Y$ nor the mask is stored. $P$ dominates for long sequences. The blockwise backward pass
recomputes the weights from $Q$ and $K$ instead, see [memory_efficient_backward.md](memory_efficient_backward.md). `context.nbytes` reports
the size. Because the arrays are references, the caller must not modify them in place between the
passes. Calling the ordinary functions creates no context.

**Broadcasting.** If an operand was broadcast along a batch axis, every copy contributes, and the
gradient is the sum over that axis. For $\bar A = \sum_b A_b^\top C_b$ the summed axis can be joined with the
contracted one: stacking the blocks gives one product of a longer matrix. `contract` uses this and
never materialises the gradients of the copies. The same routine performs the accumulation of weight
gradients over batch and positions, and that of shared KV heads.

**Numerics.** As in the forward pass, $s < 1$ is applied before the product, so the product overflows only
if the result does.

## Projections

**Forward.** $Y = XW + b$ with $X\,(B, T, d_{in})$, $W\,(d_{in}, d_{out})$, $b\,(d_{out})$.

**Backward.**

$$
\bar X = G W^\top \; (B, T, d_{in}), \qquad
\bar W = \sum_{b} X_b^\top G_b \; (d_{in}, d_{out}), \qquad
\bar b = \sum_{b,t} G_{bt} \; (d_{out}).
$$

$W$ and $b$ act on every token, so their gradients are sums over batch and positions, not means. An average
belongs to the loss.

**Chain rule for several uses.** If $L$ depends on $X$ through $Q = XW_Q$, $K = XW_K$ and $V = XW_V$, then
$dL = \langle \bar Q, dX\,W_Q \rangle + \langle \bar K, dX\,W_K \rangle + \langle \bar V, dX\,W_V \rangle$
and

$$
\text{self-attention: } \bar X = \bar Q W_Q^\top + \bar K W_K^\top + \bar V W_V^\top; \qquad
\text{cross-attention: } \bar X = \bar Q W_Q^\top,\; \bar Y_{src} = \bar K W_K^\top + \bar V W_V^\top .
$$

**Key bias.** A key bias $b_K$ adds the constant $s\,Q_t \cdot b_K$ to all scores of query $t$, which softmax
ignores. Its gradient is exactly zero, $\bar b_K = s \sum_t (\sum_s \bar Z_{ts}) Q_t = 0$, for every input
and mask. The computed value is rounding noise. A key bias in these layers is a parameter without any
effect.

## Multi-head attention

**Forward.** $Q, K, V$ are split into $h$ heads, each head evaluates attention, the heads are concatenated to
$H\,(B, T, h d_v)$, and $Y = H W_O + b_O$.

**Backward**, in reverse order:

1. $\bar H = G W_O^\top$, $\bar W_O = H^\top G$, $\bar b_O = \sum G$.
2. Splitting is the adjoint of concatenation: $\bar H \to (B, h, T, d_v)$.
3. The attention formulas above for every head independently.
4. Merging is the adjoint of splitting: $\bar Q\,(B, h, T, d_k) \to (B, T, h d_k)$, likewise $\bar K$, $\bar V$.
5. The projection formulas.

The columns of $\bar W_Q$ that belong to head $i$ depend on head $i$ only, so gradients can be analysed per
head (`split_head_parameters`). The context additionally stores the input, the source and $H$.

## Shared key/value heads

In grouped-query attention, head $j$ of the keys serves the $r = h/g$ query heads $i$ with
$\lfloor i g / h \rfloor = j$. $K_j$ is one variable that is used $r$ times. With explicit copies
$K^{(i)} = K_{j(i)}$, $dK^{(i)} = dK_{j(i)}$ and

$$
dL = \sum_i \langle \bar K^{(i)}, dK^{(i)} \rangle = \sum_j \Big\langle \sum_{i:\,j(i)=j} \bar K^{(i)},\, dK_j \Big\rangle
\quad\Rightarrow\quad
\bar K_j = \sum_{i:\,j(i)=j} \bar K^{(i)} = s \sum_{i:\,j(i)=j} (\bar Z^{(i)})^\top Q^{(i)} .
$$

The same holds for $V$. It is a sum, not a mean. The implementation keeps query heads in the shape
$(B, g, r, T, d_k)$ and broadcasts the KV heads along $r$, so the accumulation is the broadcast reduction from
above: $r$ products of $T$ rows become one product of $rT$ rows. Neither KV heads nor their gradients are
replicated. $r = 1$ gives multi-head and $g = 1$ multi-query attention.
`key_value_contributions` evaluates the single summands for analysis.

## Sliding window

The local implementation stores $P$, $\bar P$ and $\bar Z$ as bands $(B, T, W)$; column $j$ of row $t$ belongs to key
$t - \ell + j$ with left reach $\ell$ and right reach $\rho$.

* $\bar P$, $\bar Z$ and $\bar Q$ of query $t$ involve only the window of $t$. They are evaluated like the forward pass.
* Key $s$ appears in the overlapping windows of the queries $s - \rho \le t \le s + \ell$:

$$
\bar K_s = s_c \sum_{t=s-\rho}^{s+\ell} \bar Z_{ts} Q_t, \qquad
\bar V_s = \sum_{t=s-\rho}^{s+\ell} P_{ts} G_t \qquad (s_c \text{: score multiplier}).
$$

The queries that see key $s$ form a window with exchanged extents. `transpose_band` rearranges the band of
a matrix into the band of its transpose in $O(TW)$. The sums then have the form of the forward pass, over
windows of $Q$ and $G$. Positions outside of the sequence and padded keys have $P = 0$ and contribute nothing.
A query with an empty window has zero gradients.

Windows are strided views. Multiplying a view by $s_c$ would create an array of $TWd_k$ elements, so the
factor is applied to $Q$ or $K$ before the view is taken.

## Dtypes, overflow and underflow

See [numerical_stability.md](numerical_stability.md#gradients).

## Not covered

There is no automatic differentiation: composing the layers with other functions requires passing the
returned input gradient on by hand, as in `experiments/learning_experiment.py`. Second derivatives are not
implemented.
