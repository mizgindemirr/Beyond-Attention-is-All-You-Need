r"""Similarity, divergence and redundancy of attention heads.

Definitions for the weight matrices :math:`A_i, A_j` of two heads:

* cosine similarity
  :math:`C_{ij} = \langle A_i, A_j \rangle_F / (\lVert A_i \rVert_F \lVert A_j \rVert_F)`.
  Weights are non-negative, so ``C`` lies in ``[0, 1]``. Two unrelated but nearly uniform
  heads already have a similarity close to one.
* Jensen-Shannon divergence, averaged over the queries,
  :math:`\mathrm{JSD}(p, q) = H(\tfrac{p+q}{2}) - \tfrac{1}{2} H(p) - \tfrac{1}{2} H(q)`
  in nats. It is symmetric, lies in ``[0, ln 2]`` and stays finite where one head assigns
  zero weight, unlike the Kullback-Leibler divergence.
* effective number of heads :math:`\exp(-\sum_k \lambda_k \ln \lambda_k)` with the
  eigenvalues :math:`\lambda_k` of ``C / h``. It is one if all heads are equal up to scale
  and ``h`` if they are mutually orthogonal. This is the Vendi score (Friedman and Dieng,
  2022) of the heads under the cosine kernel.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from attention.analysis._weights import (
    Float64Array,
    apply_query_mask,
    as_distributions,
    entropy,
    mean_over_queries,
)


class HeadRedundancy(NamedTuple):
    """Redundancy statistics of a set of heads.

    Attributes
    ----------
    mean_similarity:
        Mean cosine similarity of each head to the other heads, shape ``(..., h)``.
    max_similarity:
        Cosine similarity of each head to its most similar other head, ``(..., h)``.
    effective_heads:
        Effective number of heads in ``[1, h]``, shape ``(...)``.

    The first two are NaN for ``h = 1``.
    """

    mean_similarity: Float64Array
    max_similarity: Float64Array
    effective_heads: Float64Array


def head_cosine_similarity(
    weights: ArrayLike, *, query_mask: ArrayLike | None = None
) -> Float64Array:
    """Return the matrix ``C`` of cosine similarities, shape ``(..., h, h)``.

    Only queries selected by ``query_mask`` ``(..., T)`` contribute. Entries involving a
    head without any contributing row are NaN.
    """
    p, valid = as_distributions(weights, min_ndim=3)
    p *= apply_query_mask(valid, query_mask)[..., np.newaxis]
    flat = p.reshape(*p.shape[:-2], p.shape[-2] * p.shape[-1])
    norm = np.linalg.norm(flat, axis=-1, keepdims=True)
    flat /= np.where(norm > 0, norm, 1.0)
    similarity = np.clip(flat @ np.swapaxes(flat, -1, -2), 0.0, 1.0)
    defined = (norm > 0) & np.swapaxes(norm > 0, -1, -2)
    return np.where(defined, similarity, np.nan)


def head_divergence(
    weights: ArrayLike, *, query_mask: ArrayLike | None = None
) -> Float64Array:
    """Return the mean Jensen-Shannon divergence of all head pairs, ``(..., h, h)``.

    A query contributes to a pair if both heads have a non-zero row for it and it is
    selected by ``query_mask``. Time ``O(B*h^2*T*S)``, memory ``O(B*h*T*S)``.
    """
    p, valid = as_distributions(weights, min_ndim=3)
    valid = apply_query_mask(valid, query_mask)
    h = p.shape[-3]
    entropies = entropy(p)
    result = np.zeros((*p.shape[:-3], h, h))
    for i in range(h):
        for j in range(i, h):
            mixture = entropy(0.5 * (p[..., i, :, :] + p[..., j, :, :]))
            divergence = mixture - 0.5 * (entropies[..., i, :] + entropies[..., j, :])
            # Rounding can produce tiny negative values for nearly equal rows.
            result[..., i, j] = result[..., j, i] = mean_over_queries(
                np.maximum(divergence, 0.0), valid[..., i, :] & valid[..., j, :]
            )
    return result


def head_redundancy(
    weights: ArrayLike, *, query_mask: ArrayLike | None = None
) -> HeadRedundancy:
    """Return redundancy statistics derived from the cosine similarity matrix."""
    similarity = head_cosine_similarity(weights, query_mask=query_mask)
    if np.isnan(similarity).any():
        raise ValueError("every head needs at least one query with non-zero weights")
    h = similarity.shape[-1]
    eigenvalues = np.maximum(np.linalg.eigvalsh(similarity / h), 0.0)
    effective = np.exp(entropy(eigenvalues))
    if h == 1:
        undefined = np.full(similarity.shape[:-1], np.nan)
        return HeadRedundancy(undefined, undefined.copy(), effective)
    diagonal = np.eye(h, dtype=np.bool_)
    others = np.where(diagonal, 0.0, similarity)
    return HeadRedundancy(others.sum(axis=-1) / (h - 1), others.max(axis=-1), effective)
