r"""Entropy of attention distributions.

For a query with attention distribution ``p`` over the keys,

.. math:: H(p) = -\sum_s p_s \ln p_s \in [0, \ln n],

where ``n`` is the number of admissible keys. The normalised entropy is
:math:`H(p) / \ln n`: one for uniform attention, zero for a single attended key. It is
defined as zero for ``n = 1``, where the distribution is necessarily one-hot.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention.analysis._weights import (
    Float64Array,
    apply_query_mask,
    as_distributions,
    entropy,
    mean_over_queries,
)
from attention.masking import broadcast_mask


def row_entropy(weights: ArrayLike) -> Float64Array:
    """Return the entropy in nats of every row of ``(..., T, S)`` weights.

    The result has shape ``(..., T)`` and is NaN for all-zero rows.
    """
    p, valid = as_distributions(weights)
    return np.where(valid, entropy(p), np.nan)


def head_entropy(
    weights: ArrayLike, *, query_mask: ArrayLike | None = None
) -> Float64Array:
    """Return the mean row entropy in nats per head, shape ``(..., h)``.

    All-zero rows are ignored. ``query_mask`` ``(..., T)`` optionally selects the queries
    to average over, for example to exclude padding. The result is NaN for a head
    without any remaining query.
    """
    p, valid = as_distributions(weights, min_ndim=3)
    return mean_over_queries(entropy(p), apply_query_mask(valid, query_mask))


def normalized_head_entropy(
    weights: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    query_mask: ArrayLike | None = None,
) -> Float64Array:
    """Return the mean normalised row entropy per head, shape ``(..., h)``.

    ``mask`` is the attention mask used to compute the weights, broadcastable to
    ``(..., T, S)`` without a head axis. It determines the number of admissible keys of
    each query. Without it all ``S`` keys count as admissible, which understates the
    normalised entropy of masked attention.
    """
    p, valid = as_distributions(weights, min_ndim=3)
    if mask is None:
        count = np.full(p.shape[:-1], p.shape[-1])
    else:
        shape = (*p.shape[:-3], *p.shape[-2:])
        allowed = broadcast_mask(mask, shape)[..., np.newaxis, :, :]
        if np.any((p > 0) & ~allowed):
            raise ValueError("weights are positive at positions excluded by mask")
        count = np.broadcast_to(allowed.sum(axis=-1), p.shape[:-1])
    normaliser = np.log(np.maximum(count, 2))  # rows with one key have zero entropy
    return mean_over_queries(entropy(p) / normaliser, apply_query_mask(valid, query_mask))
