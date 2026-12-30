r"""Where attention goes: weight on selected keys, and distance.

The weight that a head puts on a set of keys is compared with a boolean matrix of *targets*,

.. math:: m_i = \operatorname{mean}_{t : \exists s\, M_{ts}} \; \sum_s M_{ts} P^{(i)}_{ts},

where ``M`` marks, for example, the previous token or earlier copies of the same token. Such a
value has no meaning by itself: a head with uniform weights puts more weight on larger target sets
and on shorter contexts. :func:`uniform_attention` provides the weights for this baseline.

A high value describes where the weights are on the given tokens. It shows neither what the head
is for nor that the model depends on it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import BoolArray
from attention.analysis._weights import (
    Float64Array,
    apply_query_mask,
    as_distributions,
    mean_over_queries,
)
from attention.masking import as_mask, causal_mask


def attention_on_targets(
    weights: ArrayLike, targets: ArrayLike, *, query_mask: ArrayLike | None = None
) -> Float64Array:
    """Return the mean weight on the target keys per head, shape ``(..., h)``.

    ``targets`` is a boolean array ``(..., T, S)`` without a head axis. Queries without a target,
    all-zero rows and queries excluded by ``query_mask`` ``(..., T)`` are not averaged. The result
    is NaN if no query remains.
    """
    p, valid = as_distributions(weights, min_ndim=3)
    selected = as_mask(targets, "targets")
    if selected.ndim < 2 or selected.shape[-2:] != p.shape[-2:]:
        raise ValueError(
            f"targets of shape {selected.shape} do not match weights of shape {p.shape}"
        )
    selected = np.broadcast_to(selected[..., np.newaxis, :, :], p.shape)
    valid = apply_query_mask(valid, query_mask) & selected.any(axis=-1)
    return mean_over_queries(np.sum(p, axis=-1, where=selected), valid)


def attention_distance(
    weights: ArrayLike, *, query_mask: ArrayLike | None = None
) -> Float64Array:
    """Return the mean distance ``sum_s P[t, s] |t - s|`` in tokens per head, ``(..., h)``.

    Positions of queries and keys must refer to the same sequence, so ``T == S``.
    """
    p, valid = as_distributions(weights, min_ndim=3)
    if p.shape[-1] != p.shape[-2]:
        raise ValueError(f"the distance requires self-attention, got weights {p.shape}")
    position = np.arange(p.shape[-1])
    distance = np.abs(position[:, np.newaxis] - position)
    return mean_over_queries((p * distance).sum(axis=-1), apply_query_mask(valid, query_mask))


def max_probability(
    weights: ArrayLike, *, query_mask: ArrayLike | None = None
) -> Float64Array:
    """Return the mean over the queries of the largest weight of a row, shape ``(..., h)``."""
    p, valid = as_distributions(weights, min_ndim=3)
    return mean_over_queries(p.max(axis=-1), apply_query_mask(valid, query_mask))


def uniform_attention(mask: ArrayLike) -> Float64Array:
    """Return the weights of a head that attends uniformly to all keys that ``mask`` admits.

    ``mask`` ``(..., T, S)`` gives weights ``(..., 1, T, S)``, i.e. with an axis for one head.
    """
    admissible = as_mask(mask)
    count = admissible.sum(axis=-1, keepdims=True)
    return (admissible / np.maximum(count, 1))[..., np.newaxis, :, :]


# Target sets for causal self-attention, all of shape (..., T, T).


def previous_token_targets(length: int) -> BoolArray:
    """Mark the key ``t - 1``. The first query has no target."""
    return np.eye(length, k=-1, dtype=np.bool_)


def first_token_targets(length: int) -> BoolArray:
    """Mark the key 0 for all queries but the first, which has no other choice."""
    targets = np.zeros((length, length), dtype=np.bool_)
    targets[1:, 0] = True
    return targets


def local_targets(length: int, window: int) -> BoolArray:
    """Mark the ``window`` most recent keys for queries that have more keys than that."""
    if window < 1:
        raise ValueError(f"window must be positive, got {window}")
    targets = causal_mask(length) & ~np.tri(length, k=-window, dtype=np.bool_)
    targets[:window] = False
    return targets


def repeated_token_targets(tokens: ArrayLike) -> BoolArray:
    """Mark all earlier positions that hold the same token as the query. ``tokens``: (..., T)."""
    ids = _as_tokens(tokens)
    same = ids[..., :, np.newaxis] == ids[..., np.newaxis, :]
    return same & np.tri(ids.shape[-1], k=-1, dtype=np.bool_)


def continuation_targets(tokens: ArrayLike) -> BoolArray:
    """Mark the positions *after* earlier copies of the token of the query.

    A model that continues a repeated sequence by looking up its first occurrence attends to them
    (the pattern of "induction heads", Olsson et al., 2022). The query itself is not a target.
    """
    repeated = repeated_token_targets(tokens)
    shifted = np.zeros_like(repeated)
    shifted[..., 1:] = repeated[..., :-1]
    return shifted & np.tri(repeated.shape[-1], k=-1, dtype=np.bool_)


def _as_tokens(tokens: ArrayLike) -> np.ndarray:
    ids = np.asarray(tokens)
    if ids.ndim < 1 or not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(f"tokens must be integers (..., T), got {ids.dtype} {ids.shape}")
    return ids
