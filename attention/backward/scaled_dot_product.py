r"""Backward pass of scaled dot-product attention.

With ``Z = s Q K^T``, ``P = softmax(Z)``, ``Y = P V`` and the upstream gradient
``G = dL/dY``, applying the chain rule in reverse order gives

.. math::
    \frac{\partial L}{\partial V} &= P^\top G, &
    \frac{\partial L}{\partial P} &= G V^\top, \\
    \frac{\partial L}{\partial Z_t} &= J(P_t) \frac{\partial L}{\partial P_t}, &
    \frac{\partial L}{\partial Q} &= s \frac{\partial L}{\partial Z} K, \qquad
    \frac{\partial L}{\partial K} = s \frac{\partial L}{\partial Z}^\top Q .

The derivation is in ``docs/backward_derivations.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from attention._numerics import FloatArray
from attention.backward._contraction import (
    as_upstream_gradient,
    contract,
    round_gradient,
)
from attention.backward.softmax import apply_jacobian
from attention.functional import AttentionResult, forward_pass, scale_factor


@dataclass(frozen=True, eq=False)
class AttentionContext:
    """Values of a forward pass that its backward pass needs.

    Attributes
    ----------
    query, key, value:
        The operands. ``query`` and ``key`` enter the gradients of each other, ``value``
        the gradient of the weights. They are referenced, not copied.
    weights:
        Attention weights ``(..., T, S)`` in the accumulation dtype, that is, *before* the
        rounding to float16. They determine the softmax Jacobian and the gradient of the
        values. For float32 and float64 this is the array returned by the forward pass.
    factor:
        Score multiplier ``s``.

    The scores and the mask are not stored: the softmax derivative depends only on the
    weights, which are zero wherever the mask is false.

    None of the arrays may be modified between the forward and the backward pass.
    """

    query: FloatArray
    key: FloatArray
    value: FloatArray
    weights: FloatArray
    factor: float

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the operands and of the gradients."""
        return self.query.dtype

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Shape ``(..., T, d_v)`` of the attention output."""
        batch = np.broadcast_shapes(self.weights.shape[:-2], self.value.shape[:-2])
        return (*batch, self.weights.shape[-2], self.value.shape[-1])

    @property
    def nbytes(self) -> int:
        """Bytes kept alive by the context, whether or not they are shared."""
        arrays = (self.query, self.key, self.value, self.weights)
        return sum(array.nbytes for array in arrays)


class AttentionGradients(NamedTuple):
    """Gradients of the loss with respect to the quantities of one attention call.

    ``query``, ``key`` and ``value`` have the shapes of the operands. ``scores`` belongs to
    the scaled scores, the input of the softmax, and ``weights`` to its output; both have
    the shape of the weights. ``weights`` treats every entry as an independent variable,
    so it is in general non-zero at masked positions; ``scores`` is zero there. Both are
    ``None`` if a blockwise backward pass did not assemble them.
    """

    query: FloatArray
    key: FloatArray
    value: FloatArray
    scores: FloatArray | None
    weights: FloatArray | None


def scaled_dot_product_attention_forward(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    scale: float | None = None,
) -> tuple[AttentionResult, AttentionContext]:
    """Evaluate :func:`attention.scaled_dot_product_attention` and keep its context.

    The result is identical to that of the function without context.
    """
    q, k, v = np.asarray(query), np.asarray(key), np.asarray(value)
    result, weights = forward_pass(q, k, v, mask, scale)
    factor = scale_factor(scale, q.shape[-1])
    return result, AttentionContext(q, k, v, weights, factor)


def scaled_dot_product_attention_backward(
    context: AttentionContext, grad_output: ArrayLike
) -> AttentionGradients:
    """Return the gradients for the upstream gradient ``dL/dY``.

    Parameters
    ----------
    context:
        Second result of :func:`scaled_dot_product_attention_forward`.
    grad_output:
        Finite array with the shape and dtype of the attention output.

    Returns
    -------
    :class:`AttentionGradients` in the dtype of the operands. An operand that was
    broadcast in the forward pass receives the sum over the broadcast axes.

    Raises
    ------
    FloatingPointError
        If a gradient is not representable in the dtype.

    Notes
    -----
    Four matrix products of ``O(B*T*S*d)``, twice the cost of the forward pass. Two arrays
    of the size of the weights are created. float16 is accumulated in float32 and rounded
    once per returned array; small gradients can underflow to zero.
    """
    gradient = as_upstream_gradient(grad_output, context.output_shape, context.dtype)
    return round_gradients(attention_backward(context, gradient), context.dtype)


def attention_backward(
    context: AttentionContext, gradient: FloatArray
) -> AttentionGradients:
    """Unrounded backward pass; ``gradient`` has the accumulation dtype."""
    p = context.weights
    q, k, v = (
        a.astype(p.dtype, copy=False)
        for a in (context.query, context.key, context.value)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        grad_weights = contract(_transpose(gradient), _transpose(v), p.shape)
        grad_scores = apply_jacobian(p, grad_weights)
        return AttentionGradients(
            query=scaled_contract(_transpose(grad_scores), k, q.shape, context.factor),
            key=scaled_contract(grad_scores, q, k.shape, context.factor),
            value=contract(p, gradient, v.shape),
            scores=grad_scores,
            weights=grad_weights,
        )


def scaled_contract(
    a: FloatArray, b: FloatArray, shape: tuple[int, ...], factor: float
) -> FloatArray:
    """Return ``factor * contract(a, b, shape)``.

    As in the forward pass, a factor below one is applied before the product, so that no
    intermediate value exceeds the result.
    """
    if factor < 1.0:
        return contract(a, factor * b, shape)
    result = contract(a, b, shape)
    result *= factor
    return result


def round_gradients(gradients: AttentionGradients, dtype: np.dtype) -> AttentionGradients:
    """Round every field to ``dtype`` and reject non-finite values."""
    return AttentionGradients(
        *(
            None if array is None else round_gradient(array, dtype, name)
            for name, array in gradients._asdict().items()
        )
    )


def _transpose(x: FloatArray) -> FloatArray:
    return np.swapaxes(x, -1, -2)
