"""Tests for multi-query attention."""

import tracemalloc

import numpy as np
import pytest

from attention import (
    LinearProjection,
    MultiHeadAttention,
    MultiQueryAttention,
    QKVProjection,
    causal_mask,
    expand_query_padding_mask,
    padding_mask,
)
from tests.reference import reference_layer

DTYPES = [np.float16, np.float32, np.float64]


def linear(matrix):
    return LinearProjection(np.array(matrix, dtype=float))


def test_hand_computed_two_heads_share_keys_and_values():
    # h = 2, d_k = 4, one shared head. Keys: (2 ln 3, 0, 0, 0) and 0; values 4 and 8.
    # Head 0 has q = (1,0,0,0): weights (3, 1) / 4, output 5.
    # Head 1 has q = (-1,0,0,0): scores (-ln 3, 0), weights (1, 3) / 4, output 7.
    query = np.zeros((1, 8))
    query[0, 0], query[0, 4] = 1.0, -1.0
    layer = MultiQueryAttention(
        query=linear(query),
        key=linear([[1, 0, 0, 0], [0, 0, 0, 0]]),
        value=linear([[0], [1]]),
        output=linear([[1, 1], [0, 1]]),
        num_heads=2,
    )
    output, weights = layer(np.ones((1, 1)), np.array([[2 * np.log(3.0), 4], [0, 8.0]]))
    np.testing.assert_allclose(weights, [[[0.75, 0.25]], [[0.25, 0.75]]], rtol=1e-15)
    np.testing.assert_allclose(output, [[5.0, 12.0]], rtol=1e-15)


@pytest.mark.parametrize("num_heads", [1, 2, 4])
@pytest.mark.parametrize("masked", [False, True])
def test_matches_loop_reference(num_heads, masked):
    rng = np.random.default_rng(0)
    layer = MultiQueryAttention.initialize(
        12, num_heads, rng, d_source=10, d_k=5, d_v=3, bias=True, dtype=np.float64
    )
    x, source = rng.normal(size=(2, 5, 12)), rng.normal(size=(2, 7, 10))
    mask = rng.random((2, 5, 7)) < 0.6 if masked else np.ones((2, 5, 7), dtype=bool)
    result = layer(x, source, attention_mask=mask)
    for b in range(2):
        output, weights = reference_layer(layer, 1, x[b], source[b], mask[b])
        np.testing.assert_allclose(result.weights[b], weights, rtol=1e-12)
        np.testing.assert_allclose(result.output[b], output, rtol=1e-11, atol=1e-14)


def test_equals_multi_head_attention_with_replicated_kv_weights():
    rng = np.random.default_rng(1)
    layer = MultiQueryAttention.initialize(12, 4, rng, causal=True, dtype=np.float64)
    multi_head = MultiHeadAttention(
        QKVProjection(
            layer.query,
            LinearProjection(np.tile(layer.key.weight, 4)),
            LinearProjection(np.tile(layer.value.weight, 4)),
        ),
        layer.output,
        4,
        causal=True,
    )
    x, valid = rng.normal(size=(3, 9, 12)), padding_mask([9, 4, 1])
    actual, expected = (m(x, key_padding_mask=valid) for m in (layer, multi_head))
    np.testing.assert_allclose(actual.weights, expected.weights, rtol=1e-12)
    np.testing.assert_allclose(actual.output, expected.output, rtol=1e-11, atol=1e-15)


def test_projection_shapes_and_parameter_count():
    layer = MultiQueryAttention.initialize(
        32, 4, np.random.default_rng(0), d_source=20, d_k=6, d_v=5, bias=True
    )
    assert layer.query.weight.shape == (32, 24)
    assert layer.key.weight.shape == (20, 6)
    assert layer.value.weight.shape == (20, 5)
    assert layer.output.weight.shape == (20, 32)
    expected = 32 * 24 + 20 * 6 + 20 * 5 + 20 * 32 + (24 + 6 + 5 + 32)
    assert layer.num_parameters == expected


def test_keys_and_values_are_not_replicated():
    # With T = 1 the scores are negligible. Replicating keys and values for 64 heads
    # would allocate 64 times the memory of the shared tensors.
    layer = MultiQueryAttention.initialize(64, 64, np.random.default_rng(0), d_k=8, d_v=8)
    x, source = np.ones((1, 64), np.float32), np.ones((4096, 64), np.float32)
    shared = layer.key(source).nbytes + layer.value(source).nbytes
    scores = 64 * 4096 * 4
    tracemalloc.start()
    layer(x, source)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 2 * shared + 3 * scores < 0.25 * 64 * shared


@pytest.mark.parametrize("dtype", DTYPES)
def test_masks_and_dtypes(dtype):
    rng = np.random.default_rng(2)
    layer = MultiQueryAttention.initialize(12, 3, rng, causal=True, dtype=dtype)
    x = rng.normal(size=(3, 3, 12)).astype(dtype)  # B == h == T
    valid = padding_mask([3, 1, 2])
    output, weights = layer(
        x, key_padding_mask=valid, attention_mask=expand_query_padding_mask(valid)
    )
    assert output.dtype == weights.dtype == dtype
    allowed = causal_mask(3) & valid[:, None, :] & valid[:, :, None]
    np.testing.assert_array_equal(weights > 0, np.repeat(allowed[:, None], 3, axis=1))
    np.testing.assert_array_equal(output[~valid], 0.0)
    np.testing.assert_allclose(
        weights.sum(axis=-1, dtype=float),
        np.repeat(valid[:, None], 3, axis=1),
        atol=8 * np.finfo(dtype).eps,
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_causal_outputs_do_not_depend_on_future_tokens(dtype):
    rng = np.random.default_rng(3)
    layer = MultiQueryAttention.initialize(12, 3, rng, causal=True, dtype=dtype)
    x = rng.normal(size=(8, 12)).astype(dtype)
    altered = x.copy()
    altered[5:] = 10 * rng.normal(size=(3, 12))
    before, after = layer(x).output, layer(altered).output
    np.testing.assert_array_equal(before[:5], after[:5])
    assert not np.array_equal(before[5:], after[5:])


def test_unbatched_matches_batched():
    rng = np.random.default_rng(4)
    layer = MultiQueryAttention.initialize(12, 3, rng, dtype=np.float64)
    x, source = rng.normal(size=(4, 5, 12)), rng.normal(size=(4, 7, 12))
    batched = layer(x, source)
    assert batched.output.shape == (4, 5, 12) and batched.weights.shape == (4, 3, 5, 7)
    for i in range(4):
        single = layer(x[i], source[i])
        np.testing.assert_allclose(batched.output[i], single.output, rtol=1e-11)


def test_invalid_configurations_raise():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="not divisible by num_heads"):
        MultiQueryAttention.initialize(10, 4, rng)
    with pytest.raises(ValueError, match="must be positive"):
        MultiQueryAttention.initialize(8, 0, rng)

    def make(q=(8, 8), k=(8, 4), v=(8, 4), o=(8, 8)):
        return MultiQueryAttention(*(linear(np.ones(s)) for s in (q, k, v, o)), 2)

    make()
    with pytest.raises(ValueError, match="query projection width 7"):
        make(q=(8, 7))
    with pytest.raises(ValueError, match="share the dimension d_k"):
        make(k=(8, 8))
    with pytest.raises(ValueError, match="share the input dimension"):
        make(v=(7, 4))
    with pytest.raises(ValueError, match="concatenated heads of width 8"):
        make(o=(4, 8))
    causal = MultiQueryAttention.initialize(8, 2, rng, causal=True, dtype=np.float64)
    with pytest.raises(ValueError, match="only defined for self-attention"):
        causal(np.ones((3, 8)), np.ones((3, 8)))
