"""Tests of the backward passes of grouped-query and multi-query attention."""

import tracemalloc

import numpy as np
import pytest

from attention import (
    GroupedQueryAttention,
    LinearProjection,
    MultiHeadAttention,
    MultiQueryAttention,
    QKVProjection,
    padding_mask,
)
from attention.backward import (
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    key_value_contributions,
    multi_head_attention_backward,
    multi_head_attention_forward,
    multi_query_attention_backward,
    multi_query_attention_forward,
)

DTYPES = [np.float16, np.float32, np.float64]


def grouped_layer(num_kv_heads, seed=0, dtype=np.float64, num_heads=4, **options):
    return GroupedQueryAttention.initialize(
        8, num_heads, num_kv_heads, np.random.default_rng(seed), bias=True, dtype=dtype, **options
    )


def replicate(projection, num_kv_heads, repeats):
    """Return the projection of a multi-head layer whose KV heads are explicit copies."""
    width = projection.d_out // num_kv_heads
    columns = np.arange(projection.d_out).reshape(num_kv_heads, width)
    columns = np.repeat(columns, repeats, axis=0).ravel()
    return LinearProjection(projection.weight[:, columns], projection.bias[columns])


def as_multi_head(layer):
    """Return the multi-head layer that computes the same function."""
    g = layer.num_kv_heads
    repeats = layer.num_heads // g
    return MultiHeadAttention(
        QKVProjection(
            layer.query,
            replicate(layer.key, g, repeats),
            replicate(layer.value, g, repeats),
        ),
        layer.output,
        layer.num_heads,
        layer.causal,
    )


def differentiate(layer, forward, backward, x, upstream, source=None, **masks):
    result, context = forward(layer, x, source, **masks)
    return result, context, backward(context, upstream)


GROUPED = (grouped_query_attention_forward, grouped_query_attention_backward)
MULTI_QUERY = (multi_query_attention_forward, multi_query_attention_backward)
MULTI_HEAD = (multi_head_attention_forward, multi_head_attention_backward)


def assert_same_gradients(a, b, atol=1e-13):
    np.testing.assert_allclose(a.input, b.input, atol=atol)
    assert (a.source is None) == (b.source is None)
    if a.source is not None:
        np.testing.assert_allclose(a.source, b.source, atol=atol)
    for name in ("query", "key", "value", "output"):
        for left, right in zip(getattr(a, name), getattr(b, name)):
            np.testing.assert_allclose(left, right, atol=atol)
    for left, right in zip(a.attention, b.attention):
        np.testing.assert_allclose(left, right, atol=atol)


@pytest.mark.parametrize("cross", [False, True])
def test_full_groups_equal_multi_head(cross):
    layer = grouped_layer(4, causal=not cross)
    rng = np.random.default_rng(1)
    x, upstream = rng.normal(size=(2, 2, 6, 8))
    source = rng.normal(size=(2, 7, 8)) if cross else None
    masks = {"key_padding_mask": padding_mask([7, 3] if cross else [6, 3])}
    a = differentiate(layer, *GROUPED, x, upstream, source, **masks)
    b = differentiate(as_multi_head(layer), *MULTI_HEAD, x, upstream, source, **masks)
    np.testing.assert_allclose(a[0].output, b[0].output, atol=1e-14)
    assert_same_gradients(a[2], b[2])


@pytest.mark.parametrize("cross", [False, True])
def test_one_group_equals_multi_query(cross):
    layer = grouped_layer(1, causal=not cross)
    multi_query = MultiQueryAttention(
        layer.query, layer.key, layer.value, layer.output, 4, layer.causal
    )
    rng = np.random.default_rng(2)
    x, upstream = rng.normal(size=(2, 2, 6, 8))
    source = rng.normal(size=(2, 7, 8)) if cross else None
    a = differentiate(layer, *GROUPED, x, upstream, source)
    b = differentiate(multi_query, *MULTI_QUERY, x, upstream, source)
    np.testing.assert_allclose(a[0].output, b[0].output, atol=1e-14)
    assert_same_gradients(a[2], b[2])


@pytest.mark.parametrize("num_kv_heads", [1, 2, 4])
def test_shared_gradient_is_the_sum_over_replicated_heads(num_kv_heads):
    # The multi-head layer with copied KV heads computes the same function. By the chain
    # rule the gradient of a shared head is the sum of the gradients of its copies.
    layer = grouped_layer(num_kv_heads, seed=3, causal=True)
    rng = np.random.default_rng(4)
    x, upstream = rng.normal(size=(2, 2, 6, 8))
    masks = {"key_padding_mask": padding_mask([6, 2])}
    _, context, shared = differentiate(layer, *GROUPED, x, upstream, **masks)
    _, _, copied = differentiate(as_multi_head(layer), *MULTI_HEAD, x, upstream, **masks)
    repeats = 4 // num_kv_heads

    def summed(array, axis):
        shape = array.shape
        grouped = array.reshape(*shape[:axis], num_kv_heads, repeats, *shape[axis + 1 :])
        return grouped.sum(axis=axis + 1)

    for name in ("key", "value"):
        np.testing.assert_allclose(
            getattr(shared.attention, name), summed(getattr(copied.attention, name), 1), atol=1e-13
        )
        width = 2
        weight, bias = getattr(copied, name)
        np.testing.assert_allclose(
            getattr(shared, name).weight,
            summed(weight.reshape(8, 4, width), 1).reshape(8, -1),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            getattr(shared, name).bias, summed(bias.reshape(4, width), 0).ravel(), atol=1e-13
        )
    for name in ("query", "output"):
        np.testing.assert_allclose(
            getattr(shared, name).weight, getattr(copied, name).weight, atol=1e-13
        )
    np.testing.assert_allclose(shared.input, copied.input, atol=1e-13)
    key, value = key_value_contributions(context, shared)
    np.testing.assert_allclose(key, copied.attention.key, atol=1e-13)
    np.testing.assert_allclose(value, copied.attention.value, atol=1e-13)


def test_a_group_only_receives_gradients_from_its_own_heads():
    layer = grouped_layer(2, seed=5)
    x = np.random.default_rng(6).normal(size=(6, 8))
    # Select an upstream gradient that reaches only query heads 0 and 1 (group 0).
    heads = np.zeros((6, 8))
    heads[:, :4] = 1.0
    upstream = heads @ np.linalg.inv(layer.output.weight.T)
    _, _, g = differentiate(layer, *GROUPED, x, upstream)
    assert np.abs(g.attention.value[1]).max() < 1e-12 < np.abs(g.attention.value[0]).max()
    assert np.abs(g.attention.key[1]).max() < 1e-12 < np.abs(g.attention.key[0]).max()
    assert np.abs(g.value.weight[:, 4 // 2 :]).max() < 1e-12


@pytest.mark.parametrize("dtype", DTYPES)
def test_shapes_and_dtypes(dtype):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 6, 8)).astype(dtype)
    source = rng.normal(size=(2, 7, 5)).astype(dtype)
    options = {"d_source": 5, "dtype": dtype}
    multi_query = MultiQueryAttention.initialize(8, 4, rng, bias=True, **options)
    for layer, functions, kv_heads in (
        (grouped_layer(2, **options), GROUPED, 2),
        (multi_query, MULTI_QUERY, 1),
    ):
        plain = layer(x, source)
        result, context, g = differentiate(layer, *functions, x, x, source)
        np.testing.assert_array_equal(result.output, plain.output)
        np.testing.assert_array_equal(result.weights, plain.weights)
        assert g.key.weight.shape == layer.key.weight.shape
        assert g.value.bias.shape == layer.value.bias.shape
        assert g.attention.key.shape == (2, kv_heads, 7, 2)
        assert g.attention.query.shape == (2, 4, 6, 2)
        assert g.attention.scores.shape == g.attention.weights.shape == (2, 4, 6, 7)
        assert g.heads.shape == (2, 4, 6, 2)
        arrays = (g.input, g.source, g.heads, *g.query, *g.key, *g.output, *g.attention)
        assert all(a.dtype == dtype for a in arrays)
        assert context.attention.key.size == 2 * kv_heads * 7 * 2  # stored once


def test_backward_does_not_replicate_key_value_heads():
    # d_v is large, so replicated value gradients would dominate the memory.
    heads, length, d_v = 16, 64, 512
    rng = np.random.default_rng(8)
    layer = MultiQueryAttention.initialize(32, heads, rng, d_k=2, d_v=d_v)
    x = rng.normal(size=(length, 32)).astype(np.float32)
    result, context = multi_query_attention_forward(layer, x)
    tracemalloc.start()
    try:
        multi_query_attention_backward(context, result.output)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    replicated = heads * length * d_v * 4
    # Unavoidable: concatenated heads, their gradient (twice, as views are merged) and dW_O.
    assert peak < 3 * replicated + 3 * layer.output.weight.nbytes


def test_fully_masked_query_and_empty_batch():
    layer = grouped_layer(2, seed=9)
    x = np.random.default_rng(10).normal(size=(5, 8))
    mask = np.ones((5, 5), dtype=bool)
    mask[2] = False
    upstream = np.zeros((5, 8))
    upstream[2] = 1.0  # only the masked query enters the loss
    _, _, g = differentiate(layer, *GROUPED, x, upstream, attention_mask=mask)
    assert (g.input == 0).all() and (g.value.weight == 0).all() and (g.output.weight == 0).all()
    np.testing.assert_array_equal(g.output.bias, np.ones(8))
    _, _, g = differentiate(layer, *GROUPED, x[None][:0], upstream[None][:0])
    assert g.input.shape == (0, 5, 8) and (g.key.weight == 0).all()
