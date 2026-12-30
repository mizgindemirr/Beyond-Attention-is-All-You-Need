# Memory-Efficient Backward Pass

`attention/backward/blockwise.py` differentiates blockwise attention without keeping or creating the $T \times S$
matrices of scores and weights. The dense derivation is in
[backward_derivations.md](backward_derivations.md); the notation is the same: $Z = \sigma Q K^\top$ with the
scale $\sigma$, $P = \mathrm{softmax}(Z)$, $Y = P V$, $G = \partial L / \partial Y$.

## What is saved

| Saved by the forward pass | Elements per head |
|---|---|
| $Q$, $K$, $V$ (references to the operands) | $T d_k + S d_k + S d_v$ |
| $Y$ (for float32 and float64 the returned array itself) | $T d_v$ |
| $c_t$, $s_t$: maximum and sum of the softmax of query $t$ | $2T$ |
| masks as supplied by the caller, the causal flag, the block sizes | no copy |

The dense context holds $Q$, $K$, $V$ and the $TS$ weights instead. For float16 the context keeps $Y$ in float32,
because the rounding error of $Y$ would enter all gradients of the queries and keys.

FlashAttention-2 stores the single number $c_t + \log s_t$. Two numbers are kept here because
$e^{Z - c} / s$ avoids the logarithm and its rounding error, which the exponential amplifies for large $|c|$.

## Recomputing the weights

The final statistics determine every weight independently of all others:

$$
P_{ts} = \frac{e^{Z_{ts} - c_t}}{s_t}, \qquad Z_{ts} = \sigma \, Q_t \cdot K_s .
$$

## Softmax derivative without a complete row

With $U = \partial L / \partial P = G V^\top$, the derivative of the softmax is

$$
\frac{\partial L}{\partial Z_{ts}} = P_{ts} \Bigl( U_{ts} - \sum_r P_{tr} U_{tr} \Bigr) .
$$

The sum runs over the whole row, but it is known already:

$$
\sum_r P_{tr} U_{tr} = \sum_r P_{tr} \, (V_r \cdot G_t) = \Bigl(\sum_r P_{tr} V_r\Bigr) \cdot G_t = Y_t \cdot G_t .
$$

Therefore

$$
\boxed{\;\frac{\partial L}{\partial Z_{ts}} = P_{ts} \, \bigl(V_s \cdot G_t - Y_t \cdot G_t\bigr)\;}
$$

needs only quantities of query $t$ and key $s$. A block of rows $I$ and columns $J$ can be evaluated by itself.
A query without admissible keys has $P_t = 0$ and $Y_t = 0$ and contributes nothing.

## Accumulation

Split the queries into blocks $I$ and the keys into blocks $J$. With $D_{IJ} = \partial L / \partial Z_{IJ}$:

$$
\frac{\partial L}{\partial Q_I} = \sigma \sum_J D_{IJ} K_J, \qquad
\frac{\partial L}{\partial K_J} = \sigma \sum_I D_{IJ}^\top Q_I, \qquad
\frac{\partial L}{\partial V_J} = \sum_I P_{IJ}^\top G_I .
$$

The gradient of a query block is a sum over key blocks, those of a key block sums over query blocks. The
loop visits each pair $(I, J)$ once and adds to all three gradients:

```
for each query block I:
    r = sum(Y[I] * G[I], axis=-1)                  # Y_t . G_t
    for each key block J with an admissible pair:
        P  = exp(scale * Q[I] K[J]^T - c[I]) / s[I]
        dV[J] += P^T G[I]
        D  = P * (G[I] V[J]^T - r)
        dQ[I] += scale * D K[J]
        dK[J] += scale * D^T Q[I]
```

Blocks without admissible pairs are skipped as in the forward pass: their weights are zero. For causal
attention, about half of all blocks are not visited.

**Shared key/value heads.** If $r$ query heads read one key/value head, the gradient of the shared tensor is the
sum over these heads. The block products merge the query-head axis with the query axis before the
multiplication, so $K$, $V$ and their gradients exist once per key/value head.

**Parameters and inputs.** The gradients of $W_Q$, $W_K$, $W_V$, $W_O$ and of the inputs follow from $\partial L/\partial Q$,
$\partial L/\partial K$, $\partial L/\partial V$ by the same functions as for dense layers. They need no $T \times S$ array.

**Analysis mode.** `return_score_gradients=True` assembles the dense matrices $\partial L/\partial Z$ and
$\partial L/\partial P$. They take $2 T S$ elements per head, which is the memory that the method avoids. In blocks that
the mask removes entirely, $\partial L/\partial P$ is left at zero, whereas the dense backward pass returns $G V^\top$ there; no other gradient depends on
these entries.

## Operations

Per pair $(t, s)$: $2 d_k$ for the recomputed score, three softmax operations (shift, exponential, division),
$2 d_v$ for $U$, two for $D$ and $4 d_k + 2 d_v$ for the three gradients. The dense backward pass takes
$4(d_k + d_v) + 5$. For $d_k = d_v = d$ the ratio is

$$
\frac{10 d + 5}{8 d + 5} \approx 1.25 ,
$$

so recomputation adds a quarter to the backward pass and $2d / (12 d + 10) \approx 1/6$ to a whole step. Measured
overheads are in [memory_scaling_analysis.md](memory_scaling_analysis.md#recomputation).

## Accuracy for saturated weights

The boxed formula subtracts two numbers that agree if $Y_t \approx V_{s^{\ast}}$, that is, if one weight is almost one. Let
$\rho_t = 1 - \max_s P_{ts}$. The exact difference for $s = s^{\ast}$ is of order $\rho_t$, but $Y_t$ carries a rounding error of
order $\varepsilon$. The error of $\partial L / \partial Z_t$ is therefore

* *absolutely* of order $\varepsilon \, \lVert V \rVert \lVert G_t \rVert$, as small as for any other row;
* *relatively* to the tiny gradient of this row of order $\varepsilon / \rho_t$.

The dense backward pass first shifts $U_t$ by the entry of the largest weight and keeps a small relative error.
That shift requires the position $s^{\ast}$ and a sum over the other entries of the row, which are not available
when a block is visited.

Median relative error of $\partial L / \partial Q_t$ per query for random problems with increasing score scale, against dense
float64:

| $\rho_t$ | Queries | float32, dense | float32, blockwise | float32, shifted | float64, blockwise | float64, shifted |
|---|---|---|---|---|---|---|
| 1.0e-1 to 1.0 | 7747 | 3.9e-7 | 2.5e-7 | 2.8e-7 | 6.5e-16 | 6.4e-16 |
| 1.0e-2 to 1.0e-1 | 1059 | 2.6e-6 | 5.3e-6 | 2.6e-6 | 4.9e-15 | 5.4e-16 |
| 1.0e-3 to 1.0e-2 | 639 | 4.0e-6 | 3.0e-5 | 4.0e-6 | 3.7e-14 | 4.4e-16 |
| 1.0e-4 to 1.0e-3 | 486 | 5.5e-6 | 2.1e-4 | 5.5e-6 | 4.0e-13 | 3.8e-16 |
| 1.0e-5 to 1.0e-4 | 359 | 6.8e-6 | 2.2e-3 | 6.9e-6 | 4.2e-12 | 3.3e-16 |
| 1.0e-6 to 1.0e-5 | 313 | 7.9e-6 | 1.9e-2 | 8.1e-6 | 4.6e-11 | 3.5e-16 |
| 1.0e-8 to 1.0e-6 | 473 | 1.1e-5 | 5.6e-1 | 1.1e-5 | 9.9e-10 | 2.6e-16 |
| 1.0e-10 to 1.0e-8 | 325 | 1.1e-5 | 3.1e1 | 1.1e-5 | 7.4e-8 | 2.4e-16 |
| 1.0e-12 to 1.0e-10 | 304 | 1.5e-5 | 2.5e3 | 1.5e-5 | 9.6e-6 | 2.0e-16 |
| 1.0e-14 to 1.0e-12 | 241 | 1.8e-5 | 2.3e5 | 1.8e-5 | 8.4e-4 | 2.0e-16 |
| 1.0e-16 to 1.0e-14 | 192 | 2.2e-5 | 4.0e7 | 2.3e-5 | 1.4e-1 | 2.1e-16 |
| 1.0e-20 to 1.0e-16 | 326 | 1.9e-5 | 1.5e10 | 1.9e-5 | 9.9e-1 | 1.9e-16 |

In float32 the relative accuracy of a row is lost at $\rho_t \approx 10^{-7}$, in float64 at $10^{-16}$. Such rows
hardly contribute to sums over queries, for example to the gradient of $W_Q$, because their exact gradient is of order $\rho_t$ and
the error is of order $\varepsilon$. The limitation matters if gradients of individual saturated queries are analysed.
Use the dense backward pass, or float64, in that case. The gradient of the values is not affected.

**A remedy, analysed but not part of the interface.** The softmax derivative does not change if a constant is added to a row of $U$. With the position $m_t$ of the largest weight of query $t$,

$$
u_{ts} = (V_s - V_{m_t}) \cdot G_t, \qquad \bar u_t = \sum_{s \ne m_t} P_{ts} \, u_{ts}, \qquad \frac{\partial L}{\partial Z_{ts}} = P_{ts} (u_{ts} - \bar u_t) .
$$

The entry with the largest weight is now exactly zero, and every term of $\bar u_t$ carries a factor of order $\rho_t$, so nothing of order one is cancelled. The columns *shifted* show that this
restores the accuracy of the dense backward pass in float32 and full accuracy in float64 at any saturation. The subtraction is therefore the only cause of the error. The price is one stored index per query,
which the forward pass would have to determine across blocks, and a second pass over all key blocks, because $\bar u_t$ is not known in advance. That pass would repeat the scores and add roughly half of the
operations of the backward pass. The variant exists in `experiments/recomputation_analysis.py` for this measurement only.

## Validation

`experiments/blockwise_validation.py` compares 648 combinations of lengths ((1, 1) to (512, 512), also rectangular), block sizes (1 to 1024), masks (none, causal,
masked rows and blocks), score scales (0.01, 1, 10) and dtypes. Largest values; normalised errors are $\lVert a - b \rVert / (\lVert a \rVert + \lVert b \rVert)$:

| dtype |  | Max. absolute, from dense | Normalised, from dense | $1 - \cos$ | Dense, from float64 | Blockwise, from float64 | Max. absolute, from PyTorch | Normalised, from PyTorch |
|---|---|---|---|---|---|---|---|---|
| float16 | $Y$ | 9.8e-4 | 2.4e-5 | 1.1e-9 | 1.2e-4 | 1.2e-4 | not run | not run |
| float16 | $\partial L/\partial Q$ | 4.9e-4 | 1.3e-5 | 3.0e-10 | 1.2e-4 | 1.2e-4 | not run | not run |
| float16 | $\partial L/\partial K$ | 3.9e-3 | 4.4e-5 | 3.7e-9 | 1.2e-4 | 1.2e-4 | not run | not run |
| float16 | $\partial L/\partial V$ | 3.9e-3 | 2.7e-5 | 1.4e-9 | 1.1e-4 | 1.1e-4 | not run | not run |
| float32 | $Y$ | 3.6e-6 | 3.1e-7 | 0 | 2.8e-7 | 3.0e-7 | 2.1e-6 | 2.8e-7 |
| float32 | $\partial L/\partial Q$ | 3.3e-6 | 5.9e-7 | 0 | 6.0e-7 | 7.3e-7 | 3.8e-6 | 5.3e-7 |
| float32 | $\partial L/\partial K$ | 3.5e-5 | 4.4e-7 | 0 | 6.1e-7 | 7.0e-7 | 3.4e-5 | 4.0e-7 |
| float32 | $\partial L/\partial V$ | 4.8e-6 | 2.9e-7 | 0 | 2.9e-7 | 3.0e-7 | 4.8e-6 | 3.3e-7 |
| float64 | $Y$ | 7.5e-15 | 5.8e-16 | 0 | reference |  | 8.0e-15 | 5.2e-16 |
| float64 | $\partial L/\partial Q$ | 9.0e-15 | 1.4e-15 | 0 | reference |  | 1.1e-14 | 1.6e-15 |
| float64 | $\partial L/\partial K$ | 9.4e-14 | 1.2e-15 | 0 | reference |  | 8.9e-14 | 1.4e-15 |
| float64 | $\partial L/\partial V$ | 1.5e-14 | 5.2e-16 | 0 | reference |  | 1.9e-14 | 5.4e-16 |

The errors of blockwise and dense evaluation against float64 are of equal size. Rows without keys are not compared with PyTorch, which returns NaN for them.

Central differences ($h = 10^{-5}$, float64) for all inputs and parameters of eight layer configurations and four block sizes: the largest normalised error is
3.3e-10, the largest absolute error 2.6e-9, and every cosine similarity is 1 to the ten digits of the CSV file (256 gradients).

`tests/test_blockwise_backward.py` compares all layers with the dense backward pass for block sizes that divide
the lengths, do not divide them, exceed them, or are one. `tests/test_blockwise_reference.py` compares with
PyTorch autograd.
