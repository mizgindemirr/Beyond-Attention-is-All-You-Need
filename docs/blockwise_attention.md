# Blockwise Attention

`attention/blockwise.py` evaluates scaled dot-product attention without creating the $T \times S$ matrix of scores or weights.
`blockwise_attention` is the functional interface and `BlockwiseAttention` applies it to an existing layer. The result equals that of dense attention up to
rounding.

## Algorithm

Queries are split into blocks $I$ of $b_q$ positions, keys and values into blocks $J$ of $b_k$ positions. The last blocks may be shorter.
For every query block:

```
c = -inf, s = 0, O = 0
for each key block J with an admissible pair:
    Z  = scale * Q[I] K[J]^T,  Z = -inf where masked
    c' = max(c, max_j Z)                      # running maximum
    a  = exp(c - c')                          # rescaling factor, 1 if both are -inf
    E  = exp(Z - c')
    s' = a * s + sum_j E                      # running normaliser
    O  = (a * s / s') * O + (E / s') V[J]     # rescaled output plus new values
    c, s = c', s'
Y[I] = O
```

**Correctness.** Let $N = \sum_j e^{Z_j - c} V_j$ be the unnormalised output over the keys read so far, and suppose $O = N / s$. After the next
block the unnormalised output is $N' = \alpha N + E V_J$ (see [online_softmax.md](online_softmax.md)). Then

$$
\frac{N'}{s'} = \frac{\alpha s}{s'} \cdot \frac{N}{s} + \frac{E}{s'} V_J = O' .
$$

By induction $O$ is the exact attention output over all keys read, and after the last block it is $\mathrm{softmax}(Z) V$. $\square$

$O$ is a convex combination of values at every step because $\alpha s / s' + \sum_j E_j / s' = 1$. It cannot exceed the largest
value, whereas the unnormalised $N$ could overflow for values close to the largest representable number. Accumulating $N$ and dividing
once would save $2 d_v$ operations per query and key block; FlashAttention-2 does so.

## Memory

| Array | Elements per head |
|---|---|
| scores, exponentials and weights of one block (one buffer) | $b_q b_k$ |
| overflow check of the block | $b_q b_k$ bytes |
| scaled queries, contribution $E V_J$ | $b_q d_k$, $b_q d_v$ |
| statistics of all queries | $2T$ |
| output | $T d_v$ |
| finiteness checks of the operands and the output, one at a time | $T d_k$, $S d_k$, $S d_v$, $T d_v$ bytes |

No term contains $T S$. A test measures the peak for $T = 4096$ and requires it to be below $T^2 / 8$ bytes, an eighth of a
boolean mask. The complete formulas and measurements are in [memory_scaling_analysis.md](memory_scaling_analysis.md).

**The arithmetic complexity does not change.** All $TS$ admissible pairs are scored, at $2 d_k + 2 d_v + 5$ operations each. Blockwise attention adds
$(2 d_v + 7) T \lceil S / b_k \rceil$ operations. Memory becomes linear, time remains quadratic.

**Weights.** `weights` is `None` by default. `return_weights=True` computes them in a second pass from the final statistics and allocates
$B h T S$ elements, 4 GiB for one float32 matrix with $T = S = 32768$. The option exists for analysis and removes the advantage.

## Masks

| Mask | Argument | Memory | Treatment |
|---|---|---|---|
| causal | `causal=True` | none | keys after the last query of a block are not read; only blocks that cross the diagonal build a mask of $b_q b_k$ bytes |
| key padding | `key_padding_mask` $(\dots, S)$ | $S$ bytes per sequence | expanded per block; a block of padding is skipped |
| query padding | `attention_mask` $(\dots, T, 1)$ | $T$ bytes | broadcast view |
| arbitrary pairs | `attention_mask` $(\dots, T, S)$ | $TS$ bytes, supplied by the caller | read per block, not copied |

Masks are combined by logical AND inside of a block. A block without admissible pairs is not computed. In a batch, a block is skipped if it is excluded for
*all* sequences and heads. A block that is excluded for some of them leaves their state unchanged: the maximum over no entries is $-\infty$, so
$c' = c$, $\alpha = 1$ and the sum does not change. Queries without any admissible key get a zero output, as in dense attention.

The causal argument requires $T = S$, position $t$ of queries and keys being the same token.

## Layers and shared heads

`BlockwiseAttention(layer, query_block_size, key_block_size)` accepts self-, cross-, multi-head, multi-query and grouped-query layers. It uses their
projections and output projection. The dense causal mask that these layers build for themselves is not created.

Queries have shape $(B, g, r, T, d_k)$ for $g$ key/value heads with $r$ query heads each, keys and values $(B, g, 1, S, d)$. The axis of length one is
broadcast by the matrix product. Keys and values are neither copied nor expanded; a test compares the peak with the size of the keys. The scores have
$h = g r$ heads for every $g$, so a block takes $B h b_q b_k$ elements.

## Numerical behaviour

* The contract for NaN, infinities, overflow and dtypes is that of dense attention; see [numerical_stability.md](numerical_stability.md).
* float16 operands are widened block by block, not as a whole. The output is accumulated in float32 and rounded once.
* An overflowing score raises `FloatingPointError` unless it is masked. A key block that is skipped is not checked for overflow, since its scores are not
  computed.
* The multiplicative updates of $O$ add a rounding error per key block. Measured errors against float64 are as large as those of dense attention; see
  [memory_efficient_backward.md](memory_efficient_backward.md#validation).

## Block sizes

Both sizes are parameters and need not divide the lengths. Larger blocks reduce the number of interpreted steps, smaller ones the memory. The
default is 256 for both. Measurements and the Pareto frontier are in [memory_scaling_analysis.md](memory_scaling_analysis.md#block-sizes).

## References

See [flash_attention_foundations.md](flash_attention_foundations.md#references).
