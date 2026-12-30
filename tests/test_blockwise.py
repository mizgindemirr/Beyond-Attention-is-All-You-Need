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
    blockwise_attention,
    causal_mask,
    padding_mask,
    scaled_dot_product_attention,
)
from attention.blockwise import plan_blocks

DTYPES = [np.float16, np.float32, np.float64]
BLOCKS = [(1, 1), (5, 7), (64, 3), (8, 100), (16, 16)]


def assert_close(actual, reference, factor=32):
    assert actual.dtype == reference.dtype and actual.shape == reference.shape
    eps = np.finfo(actual.dtype).eps
    scale = np.abs(reference).max(initial=0)
    np.testing.assert_allclose(actual, reference, rtol=0, atol=factor * eps * scale)


def assert_weighted_mean_close(actual, reference, bound, eps, factor=32):
    """Allow ``bound`` for perturbed scores in addition to ``factor`` roundings of the result."""
    assert actual.dtype == reference.dtype and actual.shape == reference.shape
    rounding = factor * eps * np.abs(reference).max(initial=0)
    error = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    assert (error <= rounding + bound).all(), (error - rounding - bound).max()


def layers(rng, dtype, causal):
    options = {"causal": causal, "dtype": dtype}
    return [
        SelfAttention.initialize(16, 8, 6, rng, **options),
        MultiHeadAttention.initialize(16, 4, rng, bias=True, **options),
        MultiQueryAttention.initialize(16, 4, rng, **options),
        GroupedQueryAttention.initialize(16, 4, 2, rng, **options),
    ]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("scale", [0.01, 1.0, 30.0])
def test_rectangular_attention_matches_dense(dtype, blocks, scale, rng):
    q, k, v = (rng.normal(size=s).astype(dtype) for s in ((2, 23, 8), (2, 37, 8), (2, 37, 5)))
    allowed = rng.random((2, 23, 37)) < 0.6
    allowed[1, 4] = False
    allowed[:, :8, 14:28] = False
    options = dict(zip(("query_block_size", "key_block_size"), blocks))
    # The matrix products of a block and of the whole array may round differently, depending on the
    # processor. A score, a sum of d_k products times the scale, is off by at most
    # (d_k + 1) u scale |q| |k| in each evaluation, u = eps / 2. If all scores of a query change by
    # at most e, its weights change by a factor between exp(-2 e) and exp(2 e).
    work_eps = np.finfo(np.result_type(dtype, np.float32)).eps
    magnitude = scale * np.abs(q).astype(np.float64) @ np.abs(k).astype(np.float64).swapaxes(1, 2)
    change = 2 * (q.shape[-1] + 1) * (work_eps / 2) * magnitude.max(axis=-1, keepdims=True)
    relative = np.expm1(2 * change)
    eps = np.finfo(dtype).eps
    for mask in (None, allowed):
        dense = scaled_dot_product_attention(q, k, v, mask, scale=scale)
        result = blockwise_attention(
            q, k, v, attention_mask=mask, scale=scale, return_weights=True, **options
        )
        weights = dense.weights.astype(np.float64)
        assert_weighted_mean_close(result.weights, dense.weights, relative * weights, eps)
        output_bound = relative * (weights @ np.abs(v).astype(np.float64))
        assert_weighted_mean_close(result.output, dense.output, output_bound, eps)
    assert not result.output[1, 4].any()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("causal", [False, True])
def test_layers_match_dense(dtype, blocks, causal, rng):
    x = rng.normal(size=(2, 29, 16)).astype(dtype)
    valid = padding_mask([29, 9])
    valid[0, :6] = False  # left padding: the first causal queries have no key
    allowed = rng.random((2, 29, 29)) < 0.7
    for layer in layers(rng, dtype, causal):
        for masks in ({}, {"key_padding_mask": valid}, {"attention_mask": allowed[0]},
                      {"key_padding_mask": valid, "attention_mask": allowed}):
            dense = layer(x, **masks)
            result = BlockwiseAttention(layer, *blocks)(x, return_weights=True, **masks)
            assert_close(result.output, dense.output)
            assert_close(result.weights, dense.weights)


def test_cross_attention_layers(rng):
    x, source = rng.normal(size=(3, 11, 16)), rng.normal(size=(3, 26, 9))
    valid = padding_mask([26, 5, 0])
    for layer in (
        CrossAttention.initialize(16, 9, 4, 6, rng, dtype=np.float64),
        MultiHeadAttention.initialize(16, 4, rng, d_source=9, dtype=np.float64),
        MultiQueryAttention.initialize(16, 4, rng, d_source=9, dtype=np.float64),
        GroupedQueryAttention.initialize(16, 4, 2, rng, d_source=9, dtype=np.float64),
    ):
        wrapped = BlockwiseAttention(layer, 4, 10)
        dense = layer(x, source, key_padding_mask=valid)
        assert_close(wrapped(x, source, key_padding_mask=valid).output, dense.output)
        assert wrapped.num_parameters == sum(
            np.size(getattr(p, n))
            for p in (
                [layer.query, layer.key, layer.value, layer.output]
                if hasattr(layer, "query")
                else [layer.projection.query, layer.projection.key, layer.projection.value]
                + ([layer.output_projection] if hasattr(layer, "output_projection") else [])
            )
            for n in ("weight",)
        )


def test_batch_axes_broadcast(rng):
    q, k, v = rng.normal(size=(3, 1, 9, 4)), rng.normal(size=(2, 9, 4)), rng.normal(size=(9, 5))
    valid = padding_mask([9, 3])
    dense = scaled_dot_product_attention(q, k, v, valid[:, None, :] & causal_mask(9))
    result = blockwise_attention(
        q, k, v, causal=True, key_padding_mask=valid, query_block_size=4, key_block_size=2
    )
    assert_close(result.output, dense.output)
    values = rng.normal(size=(6, 1, 1, 9, 5))  # more batch axes than the scores
    dense = scaled_dot_product_attention(q, k, values)
    assert_close(blockwise_attention(q, k, values, query_block_size=4).output, dense.output)


def test_weights_are_only_returned_on_request(rng):
    x = rng.normal(size=(5, 4))
    assert blockwise_attention(x, x, x).weights is None
    layer = SelfAttention.initialize(4, 4, 4, rng, dtype=np.float64)
    assert BlockwiseAttention(layer)(x).weights is None


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0, 0)])
def test_empty_sequences(shape):
    q, k = np.ones((2, shape[0], 3)), np.ones((2, shape[1], 3))
    result = blockwise_attention(q, k, k, return_weights=True)
    assert result.output.shape == q.shape and not result.output.any()
    assert result.weights.shape == (2, *shape)


def visited(length, source_length, blocks, **masks):
    q, k = np.zeros((length, 2)), np.zeros((source_length, 2))
    masks = {"causal": False, "key_padding_mask": None, "attention_mask": None} | masks
    plan = plan_blocks(q, k, k, scale=None, query_block_size=blocks[0],
                       key_block_size=blocks[1], **masks)
    return [
        (rows.start, columns.start, columns.stop, excluded is not None)
        for rows in plan.query_blocks()
        for columns, excluded in plan.key_blocks(rows)
    ]


def test_causal_blocks_are_skipped_without_masks():
    # Rows 0-3 see keys 0-3, rows 4-7 keys 0-7, rows 8-9 keys 0-9; only the diagonal is masked.
    assert visited(10, 10, (4, 4), causal=True) == [
        (0, 0, 4, True),
        (4, 0, 4, False), (4, 4, 8, True),
        (8, 0, 4, False), (8, 4, 8, False), (8, 8, 10, True),
    ]
    # A key block is cut after the last visible key.
    assert visited(4, 4, (2, 4), causal=True) == [(0, 0, 2, True), (2, 0, 4, True)]


def test_masked_blocks_are_skipped():
    valid = np.arange(9) >= 3
    assert visited(4, 9, (2, 3), key_padding_mask=valid) == [
        (r, c, c + 3, False) for r in (0, 2) for c in (3, 6)
    ]
    pairs = np.ones((4, 9), bool)
    pairs[2:, :3] = False
    pairs[0, 8] = False
    assert visited(4, 9, (2, 3), attention_mask=pairs) == [
        (0, 0, 3, False), (0, 3, 6, False), (0, 6, 9, True), (2, 3, 6, False), (2, 6, 9, False),
    ]


def test_future_keys_do_not_influence_the_past(rng):
    x = rng.normal(size=(20, 6))
    y = x.copy()
    y[13:] = 1e3
    a, b = (blockwise_attention(z, z, z, causal=True, query_block_size=6, key_block_size=4)
            for z in (x, y))
    np.testing.assert_allclose(a.output[:13], b.output[:13], rtol=1e-13)


@pytest.mark.parametrize("dtype", DTYPES)
def test_extreme_scores_and_values(dtype):
    big = np.finfo(dtype).max
    q = np.array([[1.0], [-1.0]], dtype)
    k = np.array([[-1000.0], [1000.0], [1000.0], [0.0]], dtype)
    v = np.array([[big], [big], [big], [-big]], dtype)
    result = blockwise_attention(q, k, v, key_block_size=1)
    np.testing.assert_array_equal(result.output, [[big], [big]])


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_rounded_weights_do_not_overflow_the_largest_value(dtype, rng):
    """Weights that sum to slightly more than one must not turn the largest value into infinity."""
    big = np.finfo(dtype).max
    q, k = rng.normal(size=(2, 256, 8)).astype(dtype)
    v = np.full((256, 1), big, dtype)
    result = blockwise_attention(q, k, v, query_block_size=64, key_block_size=16)
    np.testing.assert_allclose(result.output / big, 1.0, rtol=100 * np.finfo(dtype).eps)


def test_overflowing_scores_raise_unless_masked():
    q = np.full((1, 1), 1e30, np.float32)
    k = np.array([[1e30], [1.0]], np.float32)
    with pytest.raises(FloatingPointError, match="overflowed"):
        blockwise_attention(q, k, k, key_block_size=1)
    for size in (1, 2):
        result = blockwise_attention(
            q, k, k, key_padding_mask=np.array([False, True]), key_block_size=size
        )
        np.testing.assert_array_equal(result.output, [[1.0]])


def test_operands_and_masks_are_not_modified(rng):
    arrays = [rng.normal(size=(12, 4)) for _ in range(3)] + [rng.random((12, 12)) < 0.5]
    copies = [a.copy() for a in arrays]
    q, k, v, mask = arrays
    blockwise_attention(q, k, v, causal=True, attention_mask=mask, key_block_size=5)
    for a, b in zip(arrays, copies):
        np.testing.assert_array_equal(a, b)


def peak_of(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("causal", [False, True])
def test_no_dense_array_is_created(causal, rng):
    length, heads, width = 4096, 2, 4
    pairs = length * length
    x = rng.normal(size=(length, heads * width)).astype(np.float32)
    layer = MultiHeadAttention.initialize(heads * width, heads, rng, causal=causal)
    valid = np.ones(length, bool)
    valid[-100:] = False
    wrapped = BlockwiseAttention(layer, 64, 64)
    peak = peak_of(lambda: wrapped(x, key_padding_mask=valid))
    assert peak < pairs / 8  # even a boolean mask without head axis takes ``pairs`` bytes
    dense = peak_of(lambda: blockwise_attention(x, x, x, causal=causal, return_weights=True))
    assert dense > 4 * pairs


def test_shared_key_value_heads_are_not_replicated(rng):
    # Few long keys, few queries: replicated keys would dominate the peak.
    heads, source_length, width = 16, 20000, 16
    k = rng.normal(size=(1, source_length, width)).astype(np.float32)
    q = rng.normal(size=(heads, 2, width)).astype(np.float32)
    peak = peak_of(lambda: blockwise_attention(q, k, k, query_block_size=2, key_block_size=16))
    assert peak < k.nbytes


def test_invalid_arguments(rng):
    x = rng.normal(size=(4, 3))
    for name in ("query_block_size", "key_block_size"):
        for size in (0, -1):
            with pytest.raises(ValueError, match=name):
                blockwise_attention(x, x, x, **{name: size})
        with pytest.raises(TypeError):
            blockwise_attention(x, x, x, **{name: 2.5})
    with pytest.raises(ValueError, match="equal lengths"):
        blockwise_attention(x, x[:3], x[:3], causal=True)
    with pytest.raises(ValueError, match="share the length S"):
        blockwise_attention(x, x, x[:3])
    with pytest.raises(ValueError, match="d_k"):
        blockwise_attention(x, x[:, :2], x)
    with pytest.raises(ValueError, match="batch dimensions"):
        blockwise_attention(np.ones((2, 4, 3)), np.ones((3, 4, 3)), x)
    with pytest.raises(ValueError, match="must have shape"):
        blockwise_attention(x[0], x, x)
    with pytest.raises(TypeError, match="share one dtype"):
        blockwise_attention(x, x, x.astype(np.float32))
    with pytest.raises(ValueError, match="scale"):
        blockwise_attention(x, x, x, scale=0.0)
    with pytest.raises(TypeError, match="boolean"):
        blockwise_attention(x, x, x, attention_mask=np.ones((4, 4)))
    with pytest.raises(ValueError, match="key_padding_mask of shape"):
        blockwise_attention(x, x, x, key_padding_mask=np.ones(3, bool))
    with pytest.raises(ValueError, match="attention_mask of shape"):
        blockwise_attention(x, x, x, attention_mask=np.ones((2, 4, 4), bool))
    bad = x.copy()
    bad[1, 1] = np.nan
    for arguments in ((bad, x, x), (x, bad, x), (x, x, bad)):
        with pytest.raises(ValueError, match="NaN"):
            blockwise_attention(*arguments)
    layer = SelfAttention.initialize(3, 3, 3, rng, dtype=np.float64)
    with pytest.raises(ValueError, match="takes no source"):
        BlockwiseAttention(layer)(x, x)
    with pytest.raises(ValueError, match="requires a source"):
        BlockwiseAttention(CrossAttention.initialize(3, 3, 3, 3, rng, dtype=np.float64))(x)
    causal = MultiHeadAttention.initialize(3, 1, rng, causal=True, dtype=np.float64)
    with pytest.raises(ValueError, match="only defined for self-attention"):
        BlockwiseAttention(causal)(x, x)
    with pytest.raises(ValueError, match="key_block_size"):
        BlockwiseAttention(layer, 4, 0)
