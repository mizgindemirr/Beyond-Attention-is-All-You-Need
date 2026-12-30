"""Minimal usage of the attention primitives and layers.

Run ``python examples/basic_attention.py`` after installing the package.
"""

import numpy as np

from attention import (
    BlockwiseAttention,
    CrossAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    SelfAttention,
    SlidingWindowAttention,
    padding_mask,
    scaled_dot_product_attention,
)
from attention.backward import (
    grouped_query_attention_backward,
    grouped_query_attention_forward,
)


def main() -> None:
    """Run all mechanisms and one backward pass on small inputs."""
    np.set_printoptions(precision=3, suppress=True)
    rng = np.random.default_rng(0)

    query = np.array([[1.0, 0.0, 0.0, 0.0]])
    key = np.array([[2 * np.log(3.0), 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    value = np.array([[4.0, 0.0], [0.0, 8.0]])
    output, weights = scaled_dot_product_attention(query, key, value)
    print("Scaled dot-product attention")
    print("weights", weights, "output", output)

    batch, target_length, d_model = 2, 4, 16
    x = rng.normal(size=(batch, target_length, d_model)).astype(np.float32)
    valid = padding_mask([4, 2])  # the second sequence has two padding tokens
    self_attention = SelfAttention.initialize(d_model, 8, 8, rng, causal=True)
    output, weights = self_attention(x, key_padding_mask=valid)
    print("\nCausal self-attention with padding: output", output.shape)
    print("weights of the padded sequence\n", weights[1])

    source = rng.normal(size=(batch, 6, 12)).astype(np.float32)
    cross_attention = CrossAttention.initialize(d_model, 12, 8, 8, rng)
    output, weights = cross_attention(x, source)
    print("\nCross-attention: output", output.shape, "weights", weights.shape)

    multi_head = MultiHeadAttention.initialize(d_model, 4, rng, causal=True)
    output, weights = multi_head(x, key_padding_mask=valid)
    print("\nMulti-head attention: output", output.shape, "weights", weights.shape)

    grouped = GroupedQueryAttention.initialize(d_model, 4, 2, rng, causal=True)
    output, weights = grouped(x, key_padding_mask=valid)
    print("Grouped-query attention: output", output.shape, "weights", weights.shape)
    print("parameters", grouped.num_parameters, "instead of", multi_head.num_parameters)

    # Gradients of the loss sum(output^2) / 2, whose upstream gradient is the output
    result, context = grouped_query_attention_forward(grouped, x, key_padding_mask=valid)
    gradients = grouped_query_attention_backward(context, result.output)
    print("Gradients: input", gradients.input.shape, "W_K", gradients.key.weight.shape)

    windowed = SlidingWindowAttention(multi_head, window_size=2)
    output, weights = windowed(x, key_padding_mask=valid)
    print("Sliding window: output", output.shape, "banded weights", weights.shape)

    # The same function as the layer itself, evaluated without a complete weight matrix
    blockwise = BlockwiseAttention(multi_head, query_block_size=2, key_block_size=2)
    dense = multi_head(x, key_padding_mask=valid).output
    difference = np.abs(blockwise(x, key_padding_mask=valid).output - dense).max()
    print("Blockwise attention: largest difference from dense", difference)


if __name__ == "__main__":
    main()
