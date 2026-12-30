"""Context, result type and the steps common to the backward passes of all layers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from attention._heads import merge_heads, split_heads
from attention._numerics import FloatArray
from attention.backward._contraction import as_upstream_gradient, round_gradient
from attention.backward.projections import (
    ParameterGradients,
    linear_backward,
    qkv_backward,
    round_parameters,
    round_qkv_gradients,
)
from attention.backward.scaled_dot_product import (
    AttentionContext,
    AttentionGradients,
    round_gradients,
)
from attention.backward.sliding_window import SlidingWindowContext
from attention.functional import AttentionResult
from attention.projections import LinearProjection

if TYPE_CHECKING:
    from attention.backward.blockwise import BlockwiseContext


@dataclass(frozen=True, eq=False)
class LayerContext:
    """Values of the forward pass of an attention layer.

    Attributes
    ----------
    x, source:
        Inputs of the layer; ``source`` is ``None`` for self-attention. Needed for the
        gradients of ``W_Q``, ``W_K`` and ``W_V``.
    query, key, value, output:
        The projections. ``output`` is ``None`` for single-head layers.
    attention:
        Context of the attention function, with head axes.
    heads:
        Head outputs ``(..., h, T, d_v)``, the input of ``W_O``. Needed for its gradient.

    The arrays are referenced. Neither they nor the parameters may be modified before the
    backward pass.
    """

    x: FloatArray
    source: FloatArray | None
    query: LinearProjection
    key: LinearProjection
    value: LinearProjection
    output: LinearProjection | None
    attention: AttentionContext | SlidingWindowContext | BlockwiseContext
    heads: FloatArray

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the inputs, the parameters and the gradients."""
        return self.x.dtype

    @property
    def nbytes(self) -> int:
        """Bytes kept alive in addition to the inputs and the parameters.

        For float32 and float64 this includes the attention weights that the forward pass
        returns as well.
        """
        # A blockwise context already contains the head outputs, for float16 unrounded.
        counted = self.output is None or getattr(self.attention, "output", None) is self.heads
        return self.attention.nbytes + (0 if counted else self.heads.nbytes)


class LayerGradients(NamedTuple):
    """Gradients of the loss with respect to the inputs and parameters of a layer.

    Attributes
    ----------
    input:
        Gradient of ``x``. For self-attention it includes the contributions through
        queries, keys and values.
    source:
        Gradient of ``source``, or ``None`` for self-attention.
    query, key, value, output:
        Parameter gradients of the projections. ``output`` is ``None`` for single-head
        layers.
    heads:
        Gradient of the head outputs ``(..., h, T, d_v)``, the upstream gradient that each
        head receives through ``W_O``. For single-head layers it is ``grad_output``.
    attention:
        Gradients inside of the attention function, one entry per head along the axis
        before the sequence axis: queries, scores and weights have ``h`` heads, keys and
        values as many as the layer has key/value heads.
    """

    input: FloatArray
    source: FloatArray | None
    query: ParameterGradients
    key: ParameterGradients
    value: ParameterGradients
    output: ParameterGradients | None
    heads: FloatArray
    attention: AttentionGradients


class Recorder:
    """Attention function that evaluates ``forward`` and remembers its context.

    Layers accept the attention function as an argument, so the forward pass with context
    runs the same code as the ordinary one.
    """

    def __init__(
        self,
        forward: Callable[
            ..., tuple[AttentionResult, AttentionContext | SlidingWindowContext]
        ],
    ) -> None:
        self._forward = forward
        self.context: AttentionContext | SlidingWindowContext
        self.heads: FloatArray

    def __call__(self, *args: object, **kwargs: object) -> AttentionResult:
        result, self.context = self._forward(*args, **kwargs)
        self.heads = result.output
        return result


def output_backward(
    context: LayerContext, heads: FloatArray, grad_output: ArrayLike
) -> tuple[FloatArray, ParameterGradients]:
    """Differentiate ``W_O`` and split the gradient of its input into heads.

    ``heads`` are the head outputs ``(..., h, T, d_v)``. Returns their unrounded gradient
    and those of the parameters.
    """
    if context.output is None:
        raise ValueError("the context belongs to a layer without an output projection")
    concatenated = merge_heads(heads)
    shape = (*concatenated.shape[:-1], context.output.d_out)
    gradient = as_upstream_gradient(grad_output, shape, context.dtype)
    grad_concatenated, parameters = linear_backward(
        context.output, concatenated, gradient
    )
    return split_heads(grad_concatenated, heads.shape[-3]), parameters


def layer_gradients(
    context: LayerContext,
    grad_query: FloatArray,
    grad_key: FloatArray,
    grad_value: FloatArray,
    output: ParameterGradients | None,
    grad_heads: FloatArray,
    attention: AttentionGradients,
) -> LayerGradients:
    """Differentiate the projections and round all results to the layer dtype.

    ``grad_query``, ``grad_key`` and ``grad_value`` are the unrounded gradients of the
    projected sequences, with heads already merged into the feature axis.
    """
    qkv = round_qkv_gradients(
        qkv_backward(
            (context.query, context.key, context.value),
            context.x,
            context.source,
            grad_query,
            grad_key,
            grad_value,
        ),
        context.dtype,
    )
    return LayerGradients(
        *qkv,
        output=None
        if output is None
        else round_parameters(output, context.dtype, "output projection"),
        heads=round_gradient(grad_heads, context.dtype, "head outputs"),
        attention=round_gradients(attention, context.dtype),
    )


def optional_array(x: ArrayLike | None) -> np.ndarray | None:
    """Convert ``x`` to an array unless it is ``None``."""
    return None if x is None else np.asarray(x)
