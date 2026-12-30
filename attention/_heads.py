"""Internal operations shared by the multi-head, multi-query and grouped-query layers."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import BoolArray, FloatArray, require_same_dtype
from attention.masking import causal_mask, combine_masks, expand_key_padding_mask
from attention.projections import LinearProjection


def split_heads(x: FloatArray, num_heads: int) -> FloatArray:
    """Return a view of ``(..., L, h * d)`` with shape ``(..., h, L, d)``."""
    *leading, features = x.shape
    return np.swapaxes(x.reshape(*leading, num_heads, features // num_heads), -2, -3)


def merge_heads(x: FloatArray) -> FloatArray:
    """Concatenate heads: map ``(..., h, L, d)`` to ``(..., L, h * d)``.

    Inverse of :func:`split_heads`. Copies the data.
    """
    *batch, num_heads, length, features = x.shape
    return np.swapaxes(x, -2, -3).reshape(*batch, length, num_heads * features)


def validate_num_heads(num_heads: int, name: str = "num_heads") -> int:
    """Return ``num_heads`` as a positive ``int``."""
    heads = operator.index(num_heads)
    if heads < 1:
        raise ValueError(f"{name} must be positive, got {heads}")
    return heads


def validate_kv_heads(num_kv_heads: int, num_heads: int) -> int:
    """Return ``num_kv_heads`` as a positive ``int`` that divides ``num_heads``."""
    groups = validate_num_heads(num_kv_heads, "num_kv_heads")
    if num_heads % groups != 0:
        raise ValueError(
            f"num_heads={num_heads} is not divisible by num_kv_heads={groups}"
        )
    return groups


def default_head_dimensions(
    d_model: int, num_heads: int, d_k: int | None, d_v: int | None
) -> tuple[int, int]:
    """Return ``(d_k, d_v)`` per head, each defaulting to ``d_model / num_heads``."""
    if (d_k is None or d_v is None) and d_model % num_heads != 0:
        raise ValueError(
            f"d_model={d_model} is not divisible by num_heads={num_heads}; "
            "specify d_k and d_v"
        )
    width = d_model // num_heads
    return width if d_k is None else d_k, width if d_v is None else d_v


def validate_shared_kv_projections(
    query: LinearProjection,
    key: LinearProjection,
    value: LinearProjection,
    output: LinearProjection,
    num_heads: int,
    num_kv_heads: int,
) -> None:
    """Check that four projections form a layer with ``num_kv_heads`` KV heads."""
    require_same_dtype(
        query=query.weight, key=key.weight, value=value.weight, output=output.weight
    )
    if key.d_in != value.d_in:
        raise ValueError(
            "key and value projections must share the input dimension, "
            f"got {key.d_in} and {value.d_in}"
        )
    for name, projection, count in (
        ("query", query, num_heads),
        ("key", key, num_kv_heads),
        ("value", value, num_kv_heads),
    ):
        if projection.d_out % count != 0:
            raise ValueError(
                f"{name} projection width {projection.d_out} is not divisible by "
                f"{count} heads"
            )
    d_k = query.d_out // num_heads
    if key.d_out // num_kv_heads != d_k:
        raise ValueError(
            "query and key heads must share the dimension d_k, "
            f"got {d_k} and {key.d_out // num_kv_heads}"
        )
    concatenated = num_heads * (value.d_out // num_kv_heads)
    if output.d_in != concatenated:
        raise ValueError(
            "output projection must accept the concatenated heads of width "
            f"{concatenated}, got d_in={output.d_in}"
        )


def initialize_shared_kv_projections(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    rng: np.random.Generator,
    d_source: int | None,
    d_k: int | None,
    d_v: int | None,
    bias: bool,
    dtype: DTypeLike,
) -> tuple[LinearProjection, LinearProjection, LinearProjection, LinearProjection]:
    """Draw ``W_Q, W_K, W_V, W_O`` in this order with Glorot-uniform weights."""
    d_k, d_v = default_head_dimensions(d_model, num_heads, d_k, d_v)
    d_source = d_model if d_source is None else d_source
    query, key, value, output = (
        LinearProjection.initialize(d_in, d_out, rng, bias=bias, dtype=dtype)
        for d_in, d_out in (
            (d_model, num_heads * d_k),
            (d_source, num_kv_heads * d_k),
            (d_source, num_kv_heads * d_v),
            (num_heads * d_v, d_model),
        )
    )
    return query, key, value, output


def layer_mask(
    length: int,
    causal: bool,
    has_source: bool,
    key_padding_mask: ArrayLike | None,
    attention_mask: ArrayLike | None,
    head_axes: int = 1,
) -> BoolArray | None:
    """Combine the masks of a layer and insert ``head_axes`` axes before ``(T, S)``.

    The inserted axes align the batch axes of the mask with those of the scores and
    share the mask across heads.
    """
    if causal and has_source:
        raise ValueError("causal attention is only defined for self-attention")
    mask = combine_masks(
        causal_mask(length) if causal else None,
        None if key_padding_mask is None else expand_key_padding_mask(key_padding_mask),
        attention_mask,
    )
    if mask is None or mask.ndim <= 2:
        return mask
    return mask.reshape(*mask.shape[:-2], *(1,) * head_axes, *mask.shape[-2:])
