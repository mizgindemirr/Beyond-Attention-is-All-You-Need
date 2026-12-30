r"""Statistics of attention gradients.

Definitions
-----------
* *Softmax Jacobian norm*: Frobenius norm of ``J = diag(p) - p p^T``. It is a property of
  the attention weights alone. It bounds the gradient that passes the softmax from above,
  ``|J g| <= |J|_F |g|``, but does not determine it.
* *Transmission* of a query: ``|dL/dZ_t| / |dL/dP_t|``, the fraction of the actual gradient
  norm that passes the softmax. It depends on the loss as well as on the weights.
* *Participation ratio* of non-negative norms ``n_i``: ``(sum n_i^2)^2 / sum n_i^4``, the
  effective number of positions that carry the squared gradient norm. It is ``L`` if all
  ``L`` norms are equal and one if a single position carries everything.
* *Gradient similarity* of two heads: cosine of the angle between their flattened
  gradients. Unlike for attention weights it is signed.

All functions compute in float64 and describe the given arrays only.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import as_float_array
from attention.analysis._weights import Float64Array, entropy
from attention.analysis.similarity import HeadRedundancy


def softmax_jacobian_norm(probabilities: ArrayLike) -> Float64Array:
    r"""Return :math:`\|\mathrm{diag}(p) - p p^\top\|_F` along the last axis.

    The squared norm is ``sum_i p_i^2 (1 - p_i)^2 + sum_i p_i^2 (sum_{j != i} p_j^2)``.
    For the largest probability both differences are evaluated as sums over the other
    entries, which avoids cancellation when ``p`` is nearly one-hot. The Jacobian itself
    is not formed; time ``O(n log n)`` and memory ``O(n)`` per row.
    """
    p = as_float_array(probabilities, "probabilities").astype(np.float64)
    p = -np.sort(-p, axis=-1)
    complement = 1.0 - p
    complement[..., 0] = p[..., 1:].sum(axis=-1)
    squares = p**2
    other_squares = squares.sum(axis=-1, keepdims=True) - squares
    other_squares[..., 0] = squares[..., 1:].sum(axis=-1)
    return np.sqrt(np.sum(squares * (complement**2 + other_squares), axis=-1))


def gradient_transmission(
    grad_scores: ArrayLike, grad_weights: ArrayLike
) -> Float64Array:
    """Return ``|dL/dZ_t| / |dL/dP_t|`` per query, shape ``(..., T)``.

    Both arguments have shape ``(..., T, S)``. Queries with a zero gradient of the weights
    are NaN.
    """
    scores = position_norms(grad_scores)
    weights = position_norms(grad_weights)
    if scores.shape != weights.shape:
        raise ValueError(f"shapes differ: {scores.shape} and {weights.shape}")
    return np.where(weights > 0, scores / np.where(weights > 0, weights, 1.0), np.nan)


def position_norms(gradient: ArrayLike) -> Float64Array:
    """Return the Euclidean norm of every row: ``(..., L, d)`` to ``(..., L)``."""
    return np.linalg.norm(_as_gradient(gradient, 2), axis=-1)


def participation_ratio(norms: ArrayLike) -> Float64Array:
    """Return the effective number of positions of ``(..., L)`` norms; NaN if all zero."""
    n = _as_gradient(norms, 1)
    peak = np.max(np.abs(n), axis=-1, keepdims=True)
    squares = (n / np.where(peak > 0, peak, 1.0)) ** 2
    fourth = np.sum(squares**2, axis=-1)
    ratio = np.sum(squares, axis=-1) ** 2 / np.where(fourth > 0, fourth, 1.0)
    return np.where(fourth > 0, ratio, np.nan)


def head_gradient_norms(gradient: ArrayLike) -> Float64Array:
    """Return the Frobenius norm of every head: ``(..., h, L, d)`` to ``(..., h)``."""
    return np.linalg.norm(_as_gradient(gradient, 3), axis=(-2, -1))


def head_gradient_similarity(gradient: ArrayLike) -> Float64Array:
    """Return the signed cosine similarities ``(..., h, h)`` of ``(..., h, L, d)``.

    Entries involving a head with zero gradient are NaN.
    """
    g = _as_gradient(gradient, 3)
    flat = g.reshape(*g.shape[:-2], g.shape[-2] * g.shape[-1])
    norm = np.linalg.norm(flat, axis=-1, keepdims=True)
    flat = flat / np.where(norm > 0, norm, 1.0)
    similarity = np.clip(flat @ np.swapaxes(flat, -1, -2), -1.0, 1.0)
    defined = (norm > 0) & np.swapaxes(norm > 0, -1, -2)
    return np.where(defined, similarity, np.nan)


def head_gradient_redundancy(gradient: ArrayLike) -> HeadRedundancy:
    """Return redundancy statistics of head gradients ``(..., h, L, d)``.

    ``mean_similarity`` and ``max_similarity`` refer to the *signed* cosine similarities
    of each head to the others. ``effective_heads`` is the exponential entropy of the
    eigenvalues of ``C / h``: ``h`` for mutually orthogonal gradients and one if all are
    parallel or antiparallel.
    """
    similarity = head_gradient_similarity(gradient)
    if np.isnan(similarity).any():
        raise ValueError("every head needs a non-zero gradient")
    h = similarity.shape[-1]
    eigenvalues = np.maximum(np.linalg.eigvalsh(similarity / h), 0.0)
    effective = np.exp(entropy(eigenvalues))
    if h == 1:
        undefined = np.full(similarity.shape[:-1], np.nan)
        return HeadRedundancy(undefined, undefined.copy(), effective)
    diagonal = np.eye(h, dtype=np.bool_)
    total = np.where(diagonal, 0.0, similarity).sum(axis=-1)
    largest = np.where(diagonal, -np.inf, similarity).max(axis=-1)
    return HeadRedundancy(total / (h - 1), largest, effective)


def split_head_parameters(weight: ArrayLike, num_heads: int) -> Float64Array:
    """Split a projection matrix, or its gradient, ``(d_in, h*d)`` into ``(h, d_in, d)``."""
    matrix = _as_gradient(weight, 2)
    if matrix.ndim != 2 or num_heads < 1 or matrix.shape[1] % num_heads:
        raise ValueError(
            f"cannot split a matrix of shape {matrix.shape} into {num_heads} heads"
        )
    split = matrix.reshape(matrix.shape[0], num_heads, -1)
    return np.swapaxes(split, 0, 1)


def _as_gradient(gradient: ArrayLike, min_ndim: int) -> Float64Array:
    array = as_float_array(gradient, "gradient")
    if array.ndim < min_ndim:
        raise ValueError(
            f"expected at least {min_ndim} dimensions, got shape {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("gradient contains NaN or infinite values")
    return array.astype(np.float64)
