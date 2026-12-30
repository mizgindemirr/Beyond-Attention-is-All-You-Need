r"""Backward pass of the linear projections.

For ``Y = X W + b`` and ``G = dL/dY``,

.. math:: \frac{\partial L}{\partial X} = G W^\top, \qquad
          \frac{\partial L}{\partial W} = X^\top G, \qquad
          \frac{\partial L}{\partial b} = \sum_l G_l ,

where the last two are summed over all batch axes, since the parameters are shared.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import (
    FloatArray,
    as_float_array,
    require_finite,
    require_same_dtype,
)
from attention.backward._contraction import (
    as_upstream_gradient,
    contract,
    round_gradient,
)
from attention.projections import LinearProjection, QKVProjection


class ParameterGradients(NamedTuple):
    """Gradients of the parameters of one projection.

    ``weight`` has shape ``(d_in, d_out)`` and ``bias`` ``(d_out,)``; ``bias`` is ``None``
    if the projection has none.
    """

    weight: FloatArray
    bias: FloatArray | None


class LinearGradients(NamedTuple):
    """Gradients of a projection with respect to its input and its parameters."""

    input: FloatArray
    parameters: ParameterGradients


class QKVGradients(NamedTuple):
    """Gradients of the query, key and value projections.

    ``input`` belongs to ``x`` and ``source`` to the sequence of the keys and values. For
    self-attention ``source`` is ``None`` and ``input`` is the sum of the contributions
    through queries, keys and values.
    """

    input: FloatArray
    source: FloatArray | None
    query: ParameterGradients
    key: ParameterGradients
    value: ParameterGradients


def linear_projection_backward(
    projection: LinearProjection, x: ArrayLike, grad_output: ArrayLike
) -> LinearGradients:
    """Differentiate ``projection(x)``; the input ``x`` is the only context needed.

    ``grad_output`` has the shape ``(..., L, d_out)`` and dtype of the projected output.
    Time ``O(B*L*d_in*d_out)``, twice the cost of the forward pass.
    """
    inputs = _as_input(projection, x, "x")
    shape = (*inputs.shape[:-1], projection.d_out)
    gradient = as_upstream_gradient(grad_output, shape, inputs.dtype)
    grad_input, parameters = linear_backward(projection, inputs, gradient)
    return LinearGradients(
        round_gradient(grad_input, inputs.dtype, "projection input"),
        round_parameters(parameters, inputs.dtype, "projection"),
    )


def qkv_projection_backward(
    projection: QKVProjection,
    x: ArrayLike,
    source: ArrayLike | None,
    grad_query: ArrayLike,
    grad_key: ArrayLike,
    grad_value: ArrayLike,
) -> QKVGradients:
    """Differentiate ``projection(x, source)``; ``source=None`` means self-attention.

    Passing the same array as ``x`` and ``source`` treats both as separate variables and
    returns their gradients separately. ``None`` adds them up.
    """
    parts = (projection.query, projection.key, projection.value)
    inputs = _as_input(projection.query, x, "x")
    origin = inputs if source is None else _as_input(projection.key, source, "source")
    if source is None:
        _as_input(projection.key, inputs, "x")
    dtype = require_same_dtype(x=inputs, source=origin)
    gradients = [
        as_upstream_gradient(g, (*a.shape[:-1], p.d_out), dtype, name)
        for p, a, g, name in zip(
            parts,
            (inputs, origin, origin),
            (grad_query, grad_key, grad_value),
            ("grad_query", "grad_key", "grad_value"),
        )
    ]
    result = qkv_backward(parts, inputs, None if source is None else origin, *gradients)
    return round_qkv_gradients(result, dtype)


# Unrounded versions. Gradients have the accumulation dtype.


def linear_backward(
    projection: LinearProjection, x: FloatArray, gradient: FloatArray
) -> tuple[FloatArray, ParameterGradients]:
    """Return ``(dL/dx, parameter gradients)``."""
    weight = projection.weight.astype(gradient.dtype, copy=False)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        grad_input = np.matmul(gradient, weight.T)
        grad_weight = contract(
            x.astype(gradient.dtype, copy=False), gradient, weight.shape
        )
        grad_bias = None
        if projection.bias is not None:
            grad_bias = gradient.reshape(-1, projection.d_out).sum(axis=0)
    return grad_input, ParameterGradients(grad_weight, grad_bias)


def qkv_backward(
    projections: tuple[LinearProjection, LinearProjection, LinearProjection],
    x: FloatArray,
    source: FloatArray | None,
    grad_query: FloatArray,
    grad_key: FloatArray,
    grad_value: FloatArray,
) -> QKVGradients:
    """Backward pass of three projections, the last two of which share their input."""
    origin = x if source is None else source
    grad_input, query = linear_backward(projections[0], x, grad_query)
    grad_source, key = linear_backward(projections[1], origin, grad_key)
    through_values, value = linear_backward(projections[2], origin, grad_value)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        grad_source += through_values
        if source is None:
            grad_input += grad_source
    return QKVGradients(
        grad_input, None if source is None else grad_source, query, key, value
    )


def round_parameters(
    gradients: ParameterGradients, dtype: np.dtype, name: str
) -> ParameterGradients:
    """Round the gradients of one projection to ``dtype``."""
    weight, bias = gradients
    return ParameterGradients(
        round_gradient(weight, dtype, f"{name} weight"),
        None if bias is None else round_gradient(bias, dtype, f"{name} bias"),
    )


def round_qkv_gradients(gradients: QKVGradients, dtype: np.dtype) -> QKVGradients:
    """Round all fields to ``dtype``."""
    source = gradients.source
    return QKVGradients(
        round_gradient(gradients.input, dtype, "input"),
        None if source is None else round_gradient(source, dtype, "source"),
        round_parameters(gradients.query, dtype, "query projection"),
        round_parameters(gradients.key, dtype, "key projection"),
        round_parameters(gradients.value, dtype, "value projection"),
    )


def _as_input(projection: LinearProjection, x: ArrayLike, name: str) -> FloatArray:
    array = as_float_array(x, name)
    require_same_dtype(**{name: array, "weight": projection.weight})
    if array.ndim < 2 or array.shape[-1] != projection.d_in:
        raise ValueError(
            f"{name} must have shape (..., length, {projection.d_in}), got {array.shape}"
        )
    require_finite(array, name)
    return array
