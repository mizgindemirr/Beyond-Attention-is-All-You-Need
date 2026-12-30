"""Construction and combination of boolean attention masks.

Mask semantics
--------------
Every mask in this package is a **boolean** array in which

* ``True``  -- the query position may attend to the key position;
* ``False`` -- the key position is excluded, as if its score were ``-inf``.

Integer and floating-point masks are rejected. Additive masks (``0`` / ``-inf``)
and "True means padding" masks are common elsewhere, and accepting them would
silently invert or corrupt the result.

Shapes use ``T`` for the query length, ``S`` for the key length and ``...`` for any
number of leading batch dimensions. An *attention mask* broadcasts to
``(..., T, S)``. A *key padding mask* has shape ``(..., S)`` and must be expanded with
:func:`expand_key_padding_mask` before it is used as an attention mask.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import BoolArray


def as_mask(mask: ArrayLike, name: str = "mask") -> BoolArray:
    """Convert ``mask`` to an array and require a boolean dtype."""
    array = np.asarray(mask)
    if array.dtype != np.bool_:
        raise TypeError(
            f"{name} must be boolean (True = may attend), got dtype {array.dtype}"
        )
    return array


def broadcast_mask(mask: ArrayLike, shape: tuple[int, ...]) -> BoolArray:
    """Return a read-only view of ``mask`` broadcast to ``shape``.

    The mask may not enlarge ``shape``; doing so raises ``ValueError``.
    """
    array = as_mask(mask)
    try:
        return np.broadcast_to(array, shape)
    except ValueError as error:
        raise ValueError(
            f"mask of shape {array.shape} is not broadcastable to {shape}"
        ) from error


def causal_mask(length: int) -> BoolArray:
    """Return the ``(length, length)`` mask with ``M[t, s] = (s <= t)``.

    Position ``t`` may attend to itself and to earlier positions only.
    Time and memory are ``O(length**2)``.
    """
    size = operator.index(length)
    if size < 0:
        raise ValueError(f"length must be non-negative, got {size}")
    return np.tri(size, dtype=np.bool_)


def padding_mask(lengths: ArrayLike, max_length: int | None = None) -> BoolArray:
    """Return the key padding mask for right-padded sequences.

    Parameters
    ----------
    lengths:
        Integer array of shape ``(...)`` with the number of valid tokens.
    max_length:
        Padded length ``S``. Defaults to ``max(lengths)``.

    Returns
    -------
    Boolean array of shape ``(..., S)`` with ``M[..., s] = (s < lengths[...])``.
    Time and memory are ``O(B * S)`` for ``B`` sequences.
    """
    counts = np.asarray(lengths)
    if not np.issubdtype(counts.dtype, np.integer):
        raise TypeError(f"lengths must be integers, got dtype {counts.dtype}")
    if counts.size == 0:
        raise ValueError("lengths must not be empty")
    size = int(counts.max()) if max_length is None else operator.index(max_length)
    if counts.min() < 0 or counts.max() > size:
        raise ValueError(f"lengths must lie in [0, {size}]")
    return np.arange(size) < counts[..., np.newaxis]


def expand_key_padding_mask(key_padding_mask: ArrayLike) -> BoolArray:
    """Reshape a key padding mask ``(..., S)`` to an attention mask ``(..., 1, S)``.

    The inserted axis broadcasts over query positions. Without it, a ``(B, S)`` mask
    would be read as ``(T, S)`` whenever ``B == T``.
    """
    array = as_mask(key_padding_mask, "key_padding_mask")
    if array.ndim < 1:
        raise ValueError("key_padding_mask must have shape (..., S)")
    return array[..., np.newaxis, :]


def expand_query_padding_mask(query_padding_mask: ArrayLike) -> BoolArray:
    """Reshape a query padding mask ``(..., T)`` to an attention mask ``(..., T, 1)``.

    A key padding mask hides padded positions from every query but still computes an
    output *at* padded positions. Combining it with this mask removes those rows as
    well: their weights and their attention output become zero.
    """
    array = as_mask(query_padding_mask, "query_padding_mask")
    if array.ndim < 1:
        raise ValueError("query_padding_mask must have shape (..., T)")
    return array[..., np.newaxis]


def combine_masks(*masks: ArrayLike | None) -> BoolArray | None:
    """Return the broadcast logical AND of ``masks``, ignoring ``None`` entries.

    A position is attendable only if every mask allows it. Returns ``None`` when no
    mask is given, which means "no restriction".
    """
    combined: BoolArray | None = None
    for mask in masks:
        if mask is None:
            continue
        array = as_mask(mask)
        if combined is None:
            combined = array
            continue
        try:
            combined = np.logical_and(combined, array)
        except ValueError as error:
            raise ValueError(
                f"masks of shapes {combined.shape} and {array.shape} "
                "cannot be broadcast together"
            ) from error
    return combined
