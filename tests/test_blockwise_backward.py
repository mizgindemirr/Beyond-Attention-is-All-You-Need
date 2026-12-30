import tracemalloc

import numpy as np
import pytest

from attention import (
    BlockwiseAttention,
    CrossAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
    SelfAttention,
    padding_mask,
)
from attention.backward import (
    blockwise_attention_backward,
    blockwise_attention_forward,
    blockwise_layer_backward,
    blockwise_layer_forward,
    compare_gradients,
    cross_attention_forward,
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
    multi_query_attention_backward,
    multi_query_attention_forward,
    numerical_gradient,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    self_attention_forward,
    single_head_attention_backward,
)

DTYPES = [np.float16, np.float32, np.float64]
BLOCKS = [(1, 1), (5, 7), (64, 3), (8, 100)]
NAMES = ("query", "key", "value")
DENSE = {
    SelfAttention: (self_attention_forward, single_head_attention_backward),
    CrossAttention: (cross_attention_forward, single_head_attention_backward),
    MultiHeadAttention: (multi_head_attention_forward, multi_head_attention_backward),
    MultiQueryAttention: (multi_query_attention_forward, multi_query_attention_backward),
    GroupedQueryAttention: (grouped_query_attention_forward, grouped_query_attention_backward),
}


def arrays(gradients, prefix=""):
    """Yield all arrays of nested gradient tuples with their names."""
    for name, value in gradients._asdict().items():
        if hasattr(value, "_asdict"):
            yield from arrays(value, f"{prefix}{name}.")
        elif value is not None:
            yield prefix + name, value


def assert_close(actual, reference, name, factor=64, scale=None):
    assert actual.dtype == reference.dtype and actual.shape == reference.shape, name
    scale = np.abs(reference).max(initial=0) if scale is None else scale
    tolerance = factor * np.finfo(actual.dtype).eps * scale
    np.testing.assert_allclose(actual, reference, rtol=0, atol=tolerance, err_msg=name)


def assert_layer_gradients_match(layer, blocks, inputs, masks, rng):
    forward, backward = DENSE[type(layer)]
    dense, context = forward(layer, *inputs, **masks)
    upstream = rng.normal(size=dense.output.shape).astype(dense.output.dtype)
    reference = dict(arrays(backward(context, upstream)))
    wrapped = BlockwiseAttention(layer, *blocks)
    result, context = blockwise_layer_forward(wrapped, *inputs, **masks)
    np.testing.assert_array_equal(result.output, wrapped(*inputs, **masks).output)
    assert result.weights is None
    plain = blockwise_layer_backward(context, upstream)
    assert plain.attention.scores is None and plain.attention.weights is None
    actual = dict(arrays(blockwise_layer_backward(context, upstream, return_score_gradients=True)))
    assert actual.keys() == reference.keys()
    for name in reference:
        if name == "attention.weights":  # zero in skipped blocks by definition
            continue
        scale = np.abs(reference["query.bias"]).max() if name == "key.bias" else None
        assert_close(actual[name], reference[name], name, scale=scale)
    for name, array in arrays(plain):
        np.testing.assert_array_equal(array, actual[name], err_msg=name)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("causal", [False, True])
def test_self_attention_layers_match_dense(dtype, blocks, causal, rng):
    x = rng.normal(size=(2, 21, 16)).astype(dtype)
    valid = padding_mask([21, 9])
    valid[0, :6] = False
    allowed = rng.random((2, 21, 21)) < 0.7
    options = {"causal": causal, "dtype": dtype}
    for layer in (
        SelfAttention.initialize(16, 8, 6, rng, **options),
        MultiHeadAttention.initialize(16, 4, rng, bias=True, **options),
        MultiQueryAttention.initialize(16, 4, rng, **options),
        GroupedQueryAttention.initialize(16, 4, 2, rng, **options),
    ):
        for masks in ({}, {"key_padding_mask": valid, "attention_mask": allowed}):
            assert_layer_gradients_match(layer, blocks, (x,), masks, rng)


def test_cross_attention_layers_match_dense(rng):
    inputs = rng.normal(size=(3, 11, 16)), rng.normal(size=(3, 26, 9))
    masks = {"key_padding_mask": padding_mask([26, 5, 0])}
    options = {"d_source": 9, "dtype": np.float64}
    for layer in (
        CrossAttention.initialize(16, 9, 4, 6, rng, dtype=np.float64),
        MultiHeadAttention.initialize(16, 4, rng, **options),
        MultiQueryAttention.initialize(16, 4, rng, **options),
        GroupedQueryAttention.initialize(16, 4, 2, rng, **options),
    ):
        assert_layer_gradients_match(layer, (4, 10), inputs, masks, rng)


def test_source_with_more_batch_axes_than_the_queries(rng):
    layer = GroupedQueryAttention.initialize(8, 4, 2, rng, d_source=6, dtype=np.float64)
    inputs = rng.normal(size=(5, 8)), rng.normal(size=(3, 7, 6))
    result, context = blockwise_layer_forward(BlockwiseAttention(layer, 2, 3), *inputs)
    gradients = blockwise_layer_backward(context, np.ones_like(result.output))
    dense, reference = grouped_query_attention_forward(layer, *inputs)
    reference = grouped_query_attention_backward(reference, np.ones_like(dense.output))
    for name in ("input", "source"):
        assert_close(getattr(gradients, name), getattr(reference, name), name)


@pytest.mark.parametrize("factor", [1e-3, 1.0, 30.0])
def test_broadcast_operands_match_dense(factor, rng):
    # The values have a batch axis that the scores lack, the queries one of length one.
    q, k, v = (rng.normal(size=s) for s in ((1, 13, 4), (2, 17, 4), (3, 1, 17, 5)))
    dense, context = scaled_dot_product_attention_forward(q, k, v, scale=factor)
    upstream = rng.normal(size=dense.output.shape)
    reference = scaled_dot_product_attention_backward(context, upstream)
    result, context = blockwise_attention_forward(
        q, k, v, scale=factor, query_block_size=5, key_block_size=6
    )
    actual = blockwise_attention_backward(context, upstream, return_score_gradients=True)
    assert_close(result.output, dense.output, "output")
    for name in (*NAMES, "scores", "weights"):
        assert_close(getattr(actual, name), getattr(reference, name), name, factor=256)


@pytest.mark.parametrize("causal", [False, True])
def test_gradients_match_finite_differences(causal, rng):
    operands = {n: rng.normal(size=s) for n, s in zip(NAMES, ((2, 7, 3), (7, 3), (7, 2)))}
    valid = np.array([False, False, True, True, True, False, True])
    allowed = rng.random((7, 7)) < 0.8
    allowed[5] = False
    options = {"causal": causal, "key_padding_mask": valid, "attention_mask": allowed,
               "query_block_size": 3, "key_block_size": 2}
    result, context = blockwise_attention_forward(**operands, **options)
    upstream = rng.normal(size=result.output.shape)
    gradients = blockwise_attention_backward(context, upstream)
    for name in NAMES:
        def loss(array, name=name):
            output = blockwise_attention_forward(**(operands | {name: array}), **options)[0].output
            return float(np.sum(output * upstream))

        numerical = numerical_gradient(loss, operands[name])
        error = compare_gradients(getattr(gradients, name), numerical)
        assert error.normalized < 1e-9 and error.cosine_similarity > 1 - 1e-12, name


def test_row_statistics_reproduce_the_mean_of_the_upstream_gradient(rng):
    q, k, v = (rng.normal(size=(9, 4)) for _ in range(3))
    result, context = scaled_dot_product_attention_forward(q, k, v)
    g = rng.normal(size=result.output.shape)
    mean = np.sum(context.weights * (g @ v.T), axis=-1)
    np.testing.assert_allclose(np.sum(result.output * g, axis=-1), mean, rtol=1e-13)


def test_float16_keeps_the_unrounded_output(rng):
    x = rng.normal(size=(6, 4)).astype(np.float16)
    result, context = blockwise_attention_forward(x, x, x)
    assert result.output.dtype == np.float16 and context.output.dtype == np.float32
    assert context.dtype == np.float16
    wide = x.astype(np.float32)
    wide_result, wide_context = blockwise_attention_forward(wide, wide, wide)
    assert wide_context.output is wide_result.output  # shared, not copied


def test_context_size(rng):
    batch, heads, groups, length, width = 2, 4, 2, 50, 3
    layer = GroupedQueryAttention.initialize(12, heads, groups, rng)
    x = rng.normal(size=(batch, length, 12)).astype(np.float32)
    valid = np.ones((batch, length), bool)
    _, context = blockwise_layer_forward(
        BlockwiseAttention(layer), x, key_padding_mask=valid, attention_mask=np.ones((50, 50), bool)
    )
    tokens = 4 * batch * length
    # queries and output, shared keys and values, two statistics per query
    expected = tokens * (2 * heads * width + 2 * groups * width + 2 * heads)
    assert context.attention.nbytes == context.nbytes == expected
    assert context.attention.mask_nbytes == batch * length + 50 * 50
    # A query mask is broadcast along the keys and occupies one byte per query.
    _, context = blockwise_layer_forward(
        BlockwiseAttention(layer), x, attention_mask=np.ones((50, 1), bool)
    )
    assert context.attention.mask_nbytes == 50
    half = MultiHeadAttention.initialize(12, heads, rng, dtype=np.float16)
    _, context = blockwise_layer_forward(BlockwiseAttention(half), x.astype(np.float16))
    assert context.nbytes == context.attention.nbytes + context.heads.nbytes


@pytest.mark.parametrize("causal", [False, True])
def test_no_dense_array_is_created(causal, rng):
    length, heads = 4096, 2
    layer = MultiHeadAttention.initialize(8, heads, rng, causal=causal)
    x = rng.normal(size=(length, 8)).astype(np.float32)
    tracemalloc.start()
    try:
        result, context = blockwise_layer_forward(BlockwiseAttention(layer, 64, 64), x)
        blockwise_layer_backward(context, result.output)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < length * length / 8


def test_saturated_weights_have_an_absolute_error_of_rounding_size(rng):
    # The row mean is a difference of nearly equal numbers here; see the documentation.
    q, k, v = 1e3 * rng.normal(size=(8, 4)), rng.normal(size=(9, 4)), rng.normal(size=(9, 3))
    dense, context = scaled_dot_product_attention_forward(q, k, v)
    upstream = rng.normal(size=dense.output.shape)
    reference = scaled_dot_product_attention_backward(context, upstream)
    _, context = blockwise_attention_forward(q, k, v, key_block_size=4)
    actual = blockwise_attention_backward(context, upstream, return_score_gradients=True)
    np.testing.assert_allclose(actual.scores, reference.scores, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual.value, reference.value, rtol=1e-12)


def test_invalid_arguments(rng):
    x = rng.normal(size=(5, 4))
    _, context = blockwise_attention_forward(x, x, x)
    with pytest.raises(ValueError, match="shape"):
        blockwise_attention_backward(context, x[:4])
    with pytest.raises(TypeError, match="dtype"):
        blockwise_attention_backward(context, x.astype(np.float32))
    layer = MultiHeadAttention.initialize(4, 2, rng, dtype=np.float64)
    result, dense = multi_head_attention_forward(layer, x)
    with pytest.raises(TypeError, match="blockwise forward pass"):
        blockwise_layer_backward(dense, result.output)
    with pytest.raises(FloatingPointError, match="overflowed"):
        big = np.full((3, 1), 1e25, np.float32)
        _, context = blockwise_attention_forward(np.zeros((2, 1), np.float32), big, big)
        blockwise_attention_backward(context, np.full((2, 1), 1e25, np.float32))
