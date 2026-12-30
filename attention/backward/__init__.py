"""Manually derived backward passes of the attention mechanisms.

Differentiation is requested explicitly. Every mechanism has a function ``*_forward`` that
returns the ordinary result and a context, and a function ``*_backward`` that maps the
context and the gradient of the loss with respect to the output to all other gradients::

    result, context = multi_head_attention_forward(layer, x)
    gradients = multi_head_attention_backward(context, grad_output)

Calling a layer directly neither creates nor keeps a context. There is no tape and no
automatic differentiation: each backward pass is an explicit formula, derived in
``docs/backward_derivations.md``.
"""

from attention.backward._layers import LayerContext, LayerGradients
from attention.backward.blockwise import (
    BlockwiseContext,
    blockwise_attention_backward,
    blockwise_attention_forward,
    blockwise_layer_backward,
    blockwise_layer_forward,
)
from attention.backward.checking import (
    GradientError,
    compare_gradients,
    numerical_gradient,
)
from attention.backward.grouped_query import (
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    key_value_contributions,
    multi_query_attention_backward,
    multi_query_attention_forward,
)
from attention.backward.multi_head import (
    multi_head_attention_backward,
    multi_head_attention_forward,
)
from attention.backward.projections import (
    LinearGradients,
    ParameterGradients,
    QKVGradients,
    linear_projection_backward,
    qkv_projection_backward,
)
from attention.backward.scaled_dot_product import (
    AttentionContext,
    AttentionGradients,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from attention.backward.single_head import (
    cross_attention_forward,
    self_attention_forward,
    single_head_attention_backward,
)
from attention.backward.sliding_window import (
    SlidingWindowContext,
    sliding_window_attention_backward,
    sliding_window_attention_dense_forward,
    sliding_window_attention_forward,
)
from attention.backward.sliding_window_layer import (
    sliding_window_layer_backward,
    sliding_window_layer_forward,
)
from attention.backward.softmax import softmax_backward, softmax_jacobian, softmax_jvp

__all__ = [
    "AttentionContext",
    "AttentionGradients",
    "BlockwiseContext",
    "GradientError",
    "LayerContext",
    "LayerGradients",
    "LinearGradients",
    "ParameterGradients",
    "QKVGradients",
    "SlidingWindowContext",
    "blockwise_attention_backward",
    "blockwise_attention_forward",
    "blockwise_layer_backward",
    "blockwise_layer_forward",
    "compare_gradients",
    "cross_attention_forward",
    "grouped_query_attention_backward",
    "grouped_query_attention_forward",
    "key_value_contributions",
    "linear_projection_backward",
    "multi_head_attention_backward",
    "multi_head_attention_forward",
    "multi_query_attention_backward",
    "multi_query_attention_forward",
    "numerical_gradient",
    "qkv_projection_backward",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "self_attention_forward",
    "single_head_attention_backward",
    "sliding_window_attention_backward",
    "sliding_window_attention_dense_forward",
    "sliding_window_attention_forward",
    "sliding_window_layer_backward",
    "sliding_window_layer_forward",
    "softmax_backward",
    "softmax_jacobian",
    "softmax_jvp",
]
