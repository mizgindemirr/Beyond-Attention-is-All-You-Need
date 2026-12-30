"""Tests for grouped-query attention and its limiting cases."""

import numpy as np
import pytest

from attention import (
    GroupedQueryAttention,
    LinearProjection,
    MultiHeadAttention,
    MultiQueryAttention,
    QKVProjection,
    causal_mask,
    kv_head_assignment,
    padding_mask,
)
from tests.reference import reference_layer

DTYPES = [np.float16, np.float32, np.float64]


def test_head_assignment():
    np.testing.assert_array_equal(kv_head_assignment(6, 2), [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(kv_head_assignment(4, 4), [0, 1, 2, 3])
    np.testing.assert_array_equal(kv_head_assignment(4, 1), [0, 0, 0, 0])
    with pytest.raises(ValueError, match="not divisible by num_kv_heads"):
        kv_head_assignment(6, 4)


def test_layer_uses_the_documented_head_assignment():
    # Value head g is the constant g + 1, so head i must output assignment[i] + 1.
    h, g = 6, 3
    rng = np.random.default_rng(0)
    layer = GroupedQueryAttention(
        query=LinearProjection(rng.normal(size=(4, h * 2))),
        key=LinearProjection(rng.normal(size=(4, g * 2))),
        value=LinearProjection(np.zeros((4, g)), np.arange(1.0, g + 1)),
        output=LinearProjection(np.eye(h)),
        num_heads=h,
        num_kv_heads=g,
    )
    output = layer(rng.normal(size=(5, 4))).output
    expected = np.tile(kv_head_assignment(h, g) + 1.0, (5, 1))
    np.testing.assert_allclose(output, expected, rtol=1e-14)


@pytest.mark.parametrize(("h", "g"), [(1, 1), (4, 1), (4, 2), (4, 4), (6, 2), (6, 3)])
@pytest.mark.parametrize("masked", [False, True])
def test_matches_loop_reference(h, g, masked):
    rng = np.random.default_rng(1)
    layer = GroupedQueryAttention.initialize(
        12, h, g, rng, d_source=10, d_k=5, d_v=3, bias=True, dtype=np.float64
    )
    x, source = rng.normal(size=(2, 5, 12)), rng.normal(size=(2, 7, 10))
    mask = rng.random((2, 5, 7)) < 0.6 if masked else np.ones((2, 5, 7), dtype=bool)
    result = layer(x, source, attention_mask=mask)
    for b in range(2):
        output, weights = reference_layer(layer, g, x[b], source[b], mask[b])
        np.testing.assert_allclose(result.weights[b], weights, rtol=1e-12)
        np.testing.assert_allclose(result.output[b], output, rtol=1e-11, atol=1e-14)


def limiting_case(kind, layer):
    """Return the MHA or MQA layer with the weights of a grouped-query layer."""
    if kind == "multi-head":
        projection = QKVProjection(layer.query, layer.key, layer.value)
        return MultiHeadAttention(projection, layer.output, layer.num_heads, layer.causal)
    return MultiQueryAttention(
        layer.query, layer.key, layer.value, layer.output, layer.num_heads, layer.causal
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["multi-head", "multi-query"])
@pytest.mark.parametrize("mode", ["causal", "padded", "cross"])
def test_limiting_cases_equal_multi_head_and_multi_query(dtype, kind, mode):
    h = 4
    rng = np.random.default_rng(2)
    layer = GroupedQueryAttention.initialize(
        16, h, h if kind == "multi-head" else 1, rng, causal=mode == "causal", dtype=dtype
    )
    other = limiting_case(kind, layer)
    assert other.num_parameters == layer.num_parameters
    x = rng.normal(size=(3, 9, 16)).astype(dtype)
    source = rng.normal(size=(3, 6, 16)).astype(dtype) if mode == "cross" else None
    valid = padding_mask([9, 4, 1]) if mode == "padded" else None
    actual = layer(x, source, key_padding_mask=valid)
    expected = other(x, source, key_padding_mask=valid)
    # Same arithmetic on the same operands; BLAS may be called with other strides.
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(actual.weights, expected.weights, rtol=8 * eps, atol=eps)
    np.testing.assert_allclose(actual.output, expected.output, atol=8 * eps)


def test_initialisation_agrees_with_the_limiting_cases():
    def weights(cls, *heads):
        layer = cls.initialize(16, *heads, np.random.default_rng(3), dtype=np.float64)
        if cls is MultiHeadAttention:
            p = layer.projection
            return [p.query, p.key, p.value, layer.output_projection]
        return [layer.query, layer.key, layer.value, layer.output]

    for reference, groups in ((MultiHeadAttention, 4), (MultiQueryAttention, 1)):
        for a, b in zip(weights(GroupedQueryAttention, 4, groups), weights(reference, 4)):
            np.testing.assert_array_equal(a.weight, b.weight)


@pytest.mark.parametrize("g", [1, 2, 4, 8])
def test_projection_shapes_and_parameter_count(g):
    d, h = 64, 8
    layer = GroupedQueryAttention.initialize(d, h, g, np.random.default_rng(0))
    assert layer.query.weight.shape == (d, d)
    assert layer.key.weight.shape == layer.value.weight.shape == (d, g * d // h)
    assert layer.output.weight.shape == (d, d)
    assert layer.num_parameters == 2 * d * d + 2 * d * d * g // h


@pytest.mark.parametrize("dtype", DTYPES)
def test_masks_are_shared_by_all_heads(dtype):
    rng = np.random.default_rng(4)
    # B == g == T == 3 exposes any confusion of batch, group and query axes.
    layer = GroupedQueryAttention.initialize(12, 6, 3, rng, causal=True, dtype=dtype)
    x = rng.normal(size=(3, 3, 12)).astype(dtype)
    valid = padding_mask([3, 1, 2])
    extra = np.array(rng.random((3, 3, 3)) < 0.7)
    output, weights = layer(x, key_padding_mask=valid, attention_mask=extra)
    allowed = causal_mask(3) & valid[:, None, :] & extra
    np.testing.assert_array_equal(weights > 0, np.repeat(allowed[:, None], 6, axis=1))
    np.testing.assert_array_equal(output[~allowed.any(axis=-1)], 0.0)
    assert output.dtype == weights.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_causal_outputs_do_not_depend_on_future_tokens(dtype):
    rng = np.random.default_rng(5)
    layer = GroupedQueryAttention.initialize(12, 6, 2, rng, causal=True, dtype=dtype)
    x = rng.normal(size=(8, 12)).astype(dtype)
    altered = x.copy()
    altered[5:] = 10 * rng.normal(size=(3, 12))
    before, after = layer(x).output, layer(altered).output
    np.testing.assert_array_equal(before[:5], after[:5])
    assert not np.array_equal(before[5:], after[5:])


def test_batching_and_broadcasting():
    rng = np.random.default_rng(6)
    layer = GroupedQueryAttention.initialize(12, 6, 2, rng, dtype=np.float64)
    x, source = rng.normal(size=(2, 4, 5, 12)), rng.normal(size=(7, 12))
    batched = layer(x, source)
    assert batched.output.shape == (2, 4, 5, 12)
    assert batched.weights.shape == (2, 4, 6, 5, 7)
    single = layer(x[1, 2], source)
    np.testing.assert_allclose(batched.output[1, 2], single.output, rtol=1e-11)
    assert layer(np.zeros((0, 12)), source).output.shape == (0, 12)
    np.testing.assert_array_equal(layer(x, np.zeros((0, 12))).output, 0.0)


def test_large_inputs_stay_finite():
    rng = np.random.default_rng(7)
    layer = GroupedQueryAttention.initialize(12, 6, 2, rng, dtype=np.float32)
    output, weights = layer((1e15 * rng.normal(size=(5, 12))).astype(np.float32))
    assert np.isfinite(output).all()
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-6)


def test_invalid_configurations_raise():
    rng = np.random.default_rng(0)
    for h, g, message in (
        (8, 3, "not divisible by num_kv_heads=3"),
        (4, 8, "not divisible by num_kv_heads=8"),
        (4, 0, "num_kv_heads must be positive"),
        (0, 1, "num_heads must be positive"),
        (5, 1, "d_model=16 is not divisible"),
    ):
        with pytest.raises(ValueError, match=message):
            GroupedQueryAttention.initialize(16, h, g, rng)
    with pytest.raises(TypeError):
        GroupedQueryAttention.initialize(16, 4, 2.0, rng)
    good = GroupedQueryAttention.initialize(16, 4, 2, rng)
    with pytest.raises(ValueError, match="share the dimension d_k"):
        GroupedQueryAttention(good.query, good.key, good.value, good.output, 4, 1)
    with pytest.raises(ValueError, match="not broadcastable"):
        good(np.ones((5, 16), np.float32), attention_mask=np.ones((2, 5, 5), dtype=bool))
