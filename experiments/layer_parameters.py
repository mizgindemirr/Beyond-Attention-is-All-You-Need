"""Uniform access to the parameters of all attention layers.

The layers are immutable. Gradient checks and training need modified copies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from attention import (
    BlockwiseAttention,
    CrossAttention,
    GroupedQueryAttention,
    LinearProjection,
    MultiHeadAttention,
    MultiQueryAttention,
    QKVProjection,
    SelfAttention,
    SlidingWindowAttention,
)
from attention.backward import LayerGradients

Layer = (
    SelfAttention
    | CrossAttention
    | MultiHeadAttention
    | MultiQueryAttention
    | GroupedQueryAttention
    | SlidingWindowAttention
    | BlockwiseAttention
)


def get_projections(layer: Layer) -> dict[str, LinearProjection]:
    """Return the projections of ``layer`` by name."""
    if isinstance(layer, (SlidingWindowAttention, BlockwiseAttention)):
        return get_projections(layer.attention)
    if isinstance(layer, (MultiQueryAttention, GroupedQueryAttention)):
        return {n: getattr(layer, n) for n in ("query", "key", "value", "output")}
    projections = {n: getattr(layer.projection, n) for n in ("query", "key", "value")}
    if isinstance(layer, MultiHeadAttention):
        projections["output"] = layer.output_projection
    return projections


def with_projections(layer: Layer, projections: Mapping[str, LinearProjection]) -> Layer:
    """Return a copy of ``layer`` that uses ``projections``."""
    if isinstance(layer, (SlidingWindowAttention, BlockwiseAttention)):
        return replace(layer, attention=with_projections(layer.attention, projections))
    if isinstance(layer, (MultiQueryAttention, GroupedQueryAttention)):
        return replace(layer, **projections)
    qkv = QKVProjection(*(projections[n] for n in ("query", "key", "value")))
    if isinstance(layer, MultiHeadAttention):
        return replace(layer, projection=qkv, output_projection=projections["output"])
    return replace(layer, projection=qkv)


def get_parameters(layer: Layer) -> dict[str, np.ndarray]:
    """Return all parameter arrays as ``{"query.weight": ..., "query.bias": ...}``."""
    parameters = {}
    for name, projection in get_projections(layer).items():
        parameters[f"{name}.weight"] = projection.weight
        if projection.bias is not None:
            parameters[f"{name}.bias"] = projection.bias
    return parameters


def with_parameters(layer: Layer, parameters: Mapping[str, np.ndarray]) -> Layer:
    """Return a copy of ``layer`` with the arrays of :func:`get_parameters` replaced."""
    return with_projections(
        layer,
        {
            name: LinearProjection(
                parameters[f"{name}.weight"], parameters.get(f"{name}.bias")
            )
            for name in get_projections(layer)
        },
    )


def get_parameter_gradients(gradients: LayerGradients) -> dict[str, np.ndarray]:
    """Return the parameter gradients under the names of :func:`get_parameters`."""
    result = {}
    for name in ("query", "key", "value", "output"):
        parameters = getattr(gradients, name)
        if parameters is not None:
            result[f"{name}.weight"] = parameters.weight
            if parameters.bias is not None:
                result[f"{name}.bias"] = parameters.bias
    return result
