# Foundations of FlashAttention

FlashAttention (Dao et al., 2022) is an algorithm and a GPU kernel. This document reviews the algorithm and states which
parts of it `attention/blockwise.py` contains.

> **Scope.** The implementation in this repository is a CPU reference in NumPy. It reproduces the *mathematics*: tiling,
> online normalisation, recomputation and block skipping. It is **not** a FlashAttention kernel. It does not manage a memory
> hierarchy, does not fuse operations and measures neither transfers nor GPU time. All statements about GPUs, SRAM and HBM
> below are taken from the cited papers and were not measured here.

## Observation

Standard attention writes the $T \times S$ matrices of scores and weights to memory and reads them again. On a GPU this memory is
large but slow (HBM), whereas the on-chip SRAM is fast but small. The time of an operation whose arithmetic is cheap relative to the
data it moves is determined by the transfers. Softmax, masking and dropout are of this kind: they do a few operations per
element of a matrix with $TS$ elements.

Reducing arithmetic does not help such operations. Reducing transfers does. FlashAttention therefore computes the *exact* result
and changes only the order of the computation, so that the matrices never leave the SRAM.

## Components

**Tiling.** $Q$ is split into blocks of $B_r$ rows, $K$ and $V$ into blocks of $B_c$. One block of each fits into the
SRAM together with the $B_r \times B_c$ scores. The paper uses $B_c = \lceil M / 4d \rceil$ and $B_r = \min(B_c, d)$ for an SRAM
of $M$ elements and head dimension $d$.

**Online normalisation.** A block of scores contains only part of each row, so the softmax cannot be normalised at once. The running
maximum and sum of [online_softmax.md](online_softmax.md) and a rescaled partial output replace the complete row.

**Recomputation.** The backward pass needs the weights. They are recomputed block by block from $Q$, $K$ and the
statistics. The authors describe this as a form of selective gradient checkpointing. Checkpointing usually trades time for
memory. They report that here the backward pass becomes faster in spite of additional operations, because fewer data are moved.
The derivation is in [memory_efficient_backward.md](memory_efficient_backward.md).

**Kernel fusion.** With tiling, all steps from the scores to the output can run in one GPU kernel: the operands are loaded once, and
intermediate results stay in registers and SRAM. Fusion alone is not sufficient during training, since the
intermediate matrices would still have to be written for the backward pass. That is why recomputation belongs to the method.

**Skipping blocks.** A block that a causal mask excludes entirely needs no computation.

## Arithmetic complexity

For $T = S = N$, standard and Flash attention take $O(N^2 d)$ operations. FlashAttention takes *more* operations, because it
rescales and recomputes. What decreases is

* the additional memory, from $O(N^2)$ to $O(N)$ (Theorem 1 of the paper), and
* the number of transfers.

**Linear memory does not mean linear time.** Every admissible pair of query and key is still scored. Only methods that change the
function, such as sliding-window attention, reduce the number of pairs.

## IO complexity

Count the elements moved between a slow memory of unlimited size and a fast memory of $M$ elements, with $d \le M \le Nd$.

*Standard attention* reads $Nd$ elements of input and writes and reads matrices of $N^2$ elements:
$\Theta(Nd + N^2)$ accesses.

*FlashAttention* loads blocks. A block of $K$ and $V$ has $\Theta(M)$ elements, so there are $\Theta(Nd / M)$ of them. For each of them,
all of $Q$ and the partial outputs, $\Theta(Nd)$ elements, pass through the fast memory once. The product is

$$
\Theta\!\left(\frac{N d}{M} \cdot N d\right) = \Theta\!\left(\frac{N^2 d^2}{M}\right)
$$

accesses (Theorem 2). The ratio to standard attention for large $N$ is $d^2 / M$. Transfers are saved if $d^2 \ll M$. The paper
argues that this holds for typical head dimensions of 64 to 128 and an SRAM of about 100 KB. For $M = \Theta(Nd)$ the
expression becomes $\Theta(Nd)$, the cost of reading the input.

*Lower bound* (Proposition 3): no algorithm computes exact attention with $o(N^2 d^2 / M)$ accesses for *all* $M$ in
$[d, Nd]$. The argument uses the end $M = \Theta(Nd)$ of the range, where the input alone requires $\Omega(Nd)$ accesses. It does not
exclude an improvement for particular values of $M$.

These counts describe an idealised two-level memory. The experiments of this repository measure time and allocated memory on a
CPU, whose caches are managed by the hardware. They neither confirm nor refute the IO bounds.

## Correspondence

| Element | FlashAttention | This repository |
|---|---|---|
| Block sizes | derived from the SRAM size | parameters `query_block_size`, `key_block_size` |
| Loop order | FlashAttention: key blocks outside. FlashAttention-2: query blocks outside | query blocks outside |
| Output accumulator | FlashAttention normalises after every block, FlashAttention-2 once at the end | after every block |
| Saved statistics | FlashAttention: maximum and sum. FlashAttention-2: log-sum-exp | maximum and sum |
| Weights in the backward pass | recomputed per block | recomputed per block |
| Causal mask | excluded blocks skipped | excluded blocks skipped; keys after a block are not read |
| Fusion, SRAM management, parallel work partitioning | yes | no |
| Dropout | supported | not implemented |

Normalising after every block costs $2 d_v$ operations per query and key block. The output then remains a convex combination of values,
so it cannot overflow. FlashAttention-2 avoids this work because on the GPUs considered operations outside of matrix products are
much more expensive than those inside. The paper gives a factor of 16 for the A100.

Rabe and Staats (2021) derived the same online scheme with running maximum independently and obtained the backward pass by automatic
differentiation with checkpointing of the chunks. They show $O(\sqrt N)$ memory in a practical variant and stress that the time remains
quadratic. Their memory refers to what is needed in addition to inputs and outputs.

## References

* M. Milakov, N. Gimelshein. Online normalizer calculation for softmax. 2018.
  [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)
* M. N. Rabe, C. Staats. Self-attention Does Not Need O(n²) Memory. 2021.
  [arXiv:2112.05682](https://arxiv.org/abs/2112.05682)
* T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness. Advances in Neural Information Processing Systems 35, 2022.
  [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
* T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. 2023.
  [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
