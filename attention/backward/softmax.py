r"""Derivative of the softmax.

For ``p = softmax(x)`` on a support ``A`` the Jacobian is

.. math:: J_{ij} = \frac{\partial p_i}{\partial x_j} = p_i (\delta_{ij} - p_j),
          \qquad J = \mathrm{diag}(p) - p p^\top .

It is symmetric, so the vector-Jacobian product used by the backward pass and the
Jacobian-vector product of forward differentiation are the same linear map

.. math:: J u = p \odot (u - \langle p, u \rangle \mathbf{1}),

which needs ``O(n)`` operations and memory instead of ``O(n^2)``. Entries outside of ``A``
have ``p_i = 0``; row and column ``i`` of ``J`` vanish, and so does the gradient.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import FloatArray, as_float_array, require_finite
from attention.backward._contraction import as_upstream_gradient, round_gradient


def softmax_backward(
    probabilities: ArrayLike, grad_output: ArrayLike, axis: int = -1
) -> FloatArray:
    r"""Return the vector-Jacobian product :math:`\partial L / \partial x = J^\top g`.

    Parameters
    ----------
    probabilities:
        Result of :func:`attention.softmax`. It is the only value the backward pass needs;
        the mask is implied, because excluded entries are exactly zero.
    grad_output:
        Upstream gradient :math:`g = \partial L / \partial p` with the shape and dtype of
        ``probabilities``. It must be finite but may be non-zero at masked positions.
    axis:
        The axis that was normalised.

    Returns
    -------
    Gradient with the shape and dtype of ``probabilities``. It is zero for masked entries
    and for fully masked rows, and sums to zero, up to rounding, along ``axis``.

    Raises
    ------
    FloatingPointError
        If finite inputs lead to a non-finite gradient.

    Notes
    -----
    Time and additional memory ``O(N)``. float16 is evaluated in float32.
    """
    p = _as_probabilities(probabilities)
    gradient = as_upstream_gradient(grad_output, p.shape, p.dtype)
    result = apply_jacobian(p.astype(gradient.dtype, copy=False), gradient, axis)
    return round_gradient(result, p.dtype, "softmax input")


def softmax_jvp(
    probabilities: ArrayLike, tangent: ArrayLike, axis: int = -1
) -> FloatArray:
    r"""Return the Jacobian-vector product :math:`\dot p = J \dot x`.

    ``tangent`` is the perturbation of the logits. The result equals
    :func:`softmax_backward` with the same arguments because ``J`` is symmetric.
    """
    p = _as_probabilities(probabilities)
    direction = as_upstream_gradient(tangent, p.shape, p.dtype, "tangent")
    result = apply_jacobian(p.astype(direction.dtype, copy=False), direction, axis)
    return round_gradient(result, p.dtype, "softmax output")


def softmax_jacobian(probabilities: ArrayLike) -> FloatArray:
    """Return the full Jacobian ``(..., n, n)`` over the last axis of ``(..., n)``.

    Memory is ``O(n^2)`` per row. It is meant for verification and analysis of small
    problems; no backward pass uses it.
    """
    p = _as_probabilities(probabilities)
    jacobian = -p[..., :, np.newaxis] * p[..., np.newaxis, :]
    diagonal = np.arange(p.shape[-1])
    jacobian[..., diagonal, diagonal] += p
    return jacobian


def apply_jacobian(p: FloatArray, u: FloatArray, axis: int = -1) -> FloatArray:
    r"""Return ``J u`` as a new array; operands share the accumulation dtype.

    ``J`` annihilates constants, so ``u`` may be shifted by the entry that belongs to the
    largest probability. For nearly one-hot ``p`` this matters: with the shift, the
    result for the largest entry is a sum over the *other* entries instead of a difference
    of two nearly equal numbers.
    """
    if p.shape[axis] == 0:
        return np.zeros_like(u)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        peak = np.argmax(p, axis=axis, keepdims=True)
        result = u - np.take_along_axis(u, peak, axis=axis)
        result -= np.sum(p * result, axis=axis, keepdims=True)
        result *= p
    return result


def _as_probabilities(probabilities: ArrayLike) -> FloatArray:
    p = as_float_array(probabilities, "probabilities")
    if p.ndim == 0:
        raise ValueError("probabilities must have at least one dimension")
    require_finite(p, "probabilities")
    return p
