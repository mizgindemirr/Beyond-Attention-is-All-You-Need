r"""Effective rank of attention matrices.

For the singular values :math:`\sigma_1 \ge \sigma_2 \ge \dots` of a matrix ``A``:

* effective rank (Roy and Vetterli, 2007):
  :math:`\exp(-\sum_k q_k \ln q_k)` with :math:`q_k = \sigma_k / \sum_l \sigma_l`;
* stable rank: :math:`\lVert A \rVert_F^2 / \lVert A \rVert_2^2
  = \sum_k \sigma_k^2 / \sigma_1^2`.

Both lie between one and ``rank(A)`` and vary continuously with ``A``. Uniform attention has
value one, attention that copies distinct tokens has value ``min(T, S)``. Both require the
dense ``(..., T, S)`` layout; banded weights must be expanded with ``band_to_dense`` first.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention.analysis._weights import Float64Array, as_distributions, entropy


def _singular_values(weights: ArrayLike) -> Float64Array:
    p, _ = as_distributions(weights)
    return np.linalg.svd(p, compute_uv=False)


def effective_rank(weights: ArrayLike) -> Float64Array:
    """Return the effective rank of every matrix in ``(..., T, S)``, shape ``(...)``.

    An all-zero matrix has effective rank zero.
    Time ``O(T * S * min(T, S))`` per matrix.
    """
    sigma = _singular_values(weights)
    total = sigma.sum(axis=-1, keepdims=True)
    q = sigma / np.where(total > 0, total, 1.0)
    return np.where(total[..., 0] > 0, np.exp(entropy(q)), 0.0)


def stable_rank(weights: ArrayLike) -> Float64Array:
    """Return the stable rank of every matrix in ``(..., T, S)``, shape ``(...)``.

    An all-zero matrix has stable rank zero.
    """
    sigma = _singular_values(weights)
    largest = sigma.max(axis=-1, initial=0.0)
    return (sigma**2).sum(axis=-1) / np.where(largest > 0, largest, 1.0) ** 2
