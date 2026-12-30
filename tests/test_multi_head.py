"""Mathematical and structural tests for multi-head attention."""

import numpy as np
import pytest

from attention import (
    CrossAttention,
    LinearProjection,
    MultiHeadAttention,
    QKVProjection,
    SelfAttention,
    causal_mask,
    padding_mask,
    scaled_dot_product_attention,
)
from attention._heads import merge_heads, split_heads

DTYPES = [np.float16, np.float32, np.float64]


def linear(matrix, bias=None):
    return LinearProjection(np.array(matrix, dtype=float), bias)


def per_head_reference(layer, x, source, mask=None):
    """Evaluate the definition: one attention call per head, concatenation, W_O."""
    p, h = layer.projection, layer.num_heads
    d_k, d_v = p.key.d_out // h, p.value.d_out // h
    results = [
        scaled_dot_product_attention(
            x @ p.query.weight[:, i * d_k : (i + 1) * d_k],
            source @ p.key.weight[:, i * d_k : (i + 1) * d_k],
            source @ p.value.weight[:, i * d_v : (i + 1) * d_v],
            mask,
        )
        for i in range(h)
    ]
    output = np.concatenate([r.output for r in results], axis=-1)
    weights = np.stack([r.weights for r in results], axis=-3)
    return output @ layer.output_projection.weight, weights


def test_hand_computed_two_heads():
    # d_model = 8, h = 2, d_k = 4, so scores are divided by 2 (not by sqrt(8)).
    # Head 0: q = (1,0,0,0), keys (2 ln 3, 0, 0, 0) and 0: weights (3, 1) / 4.
    # Head 1: q = 0: weights (1, 1) / 2.
    # With d_v = 1, V = [[4, 6], [8, 10]] has one column per head. The heads give
    # 3/4 * 4 + 1/4 * 8 = 5 and (6 + 10) / 2 = 8. W_O maps (a, b) to (b, a + b).
    source = np.array([[2 * np.log(3.0), 4.0, 6.0], [0.0, 8.0, 10.0]])
    key = np.zeros((3, 8))
    key[0, 0] = 1.0
    layer = MultiHeadAttention(
        QKVProjection(linear(np.eye(8)), linear(key), linear([[0, 0], [1, 0], [0, 1]])),
        linear([[0, 1], [1, 1]]),
        num_heads=2,
    )
    output, weights = layer(np.eye(8)[:1], source)
    np.testing.assert_allclose(weights, [[[0.75, 0.25]], [[0.5, 0.5]]], rtol=1e-15)
    np.testing.assert_allclose(output, [[8.0, 13.0]], rtol=1e-15)


def test_split_and_merge_heads():
    x = np.arange(12).reshape(2, 6)
    heads = split_heads(x, 3)
    np.testing.assert_array_equal(
        heads, [[[0, 1], [6, 7]], [[2, 3], [8, 9]], [[4, 5], [10, 11]]]
    )
    np.testing.assert_array_equal(merge_heads(heads), x)
    batched = np.arange(120).reshape(2, 2, 5, 6)
    assert split_heads(batched, 3).shape == (2, 2, 3, 5, 2)
    np.testing.assert_array_equal(merge_heads(split_heads(batched, 3)), batched)


@pytest.mark.parametrize("num_heads", [1, 2, 4])
@pytest.mark.parametrize("masked", [False, True])
def test_equals_independent_heads(num_heads, masked):
    rng = np.random.default_rng(0)
    layer = MultiHeadAttention.initialize(
        12, num_heads, rng, d_source=10, d_k=5, d_v=3, dtype=np.float64
    )
    x, source = rng.normal(size=(2, 5, 12)), rng.normal(size=(2, 7, 10))
    mask = rng.random((2, 5, 7)) < 0.6 if masked else None
    result = layer(x, source, attention_mask=mask)
    output, weights = per_head_reference(layer, x, source, mask)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-12)
    np.testing.assert_allclose(result.output, output, rtol=1e-11, atol=1e-14)
    assert result.output.shape == (2, 5, 12)
    assert result.weights.shape == (2, num_heads, 5, 7)


def test_single_head_with_identity_output_reduces_to_the_single_head_layers():
    rng = np.random.default_rng(1)
    projection = QKVProjection.initialize(8, 8, 6, 4, rng, dtype=np.float64)
    x, source = rng.normal(size=(5, 8)), rng.normal(size=(7, 8))
    for causal in (False, True):
        multi = MultiHeadAttention(projection, linear(np.eye(4)), 1, causal=causal)(x)
        single = SelfAttention(projection, causal=causal)(x)
        np.testing.assert_allclose(multi.output, single.output, rtol=1e-13)
        np.testing.assert_allclose(multi.weights[0], single.weights, rtol=1e-13)
    multi = MultiHeadAttention(projection, linear(np.eye(4)), 1)(x, source)
    single = CrossAttention(projection)(x, source)
    np.testing.assert_allclose(multi.output, single.output, rtol=1e-13)


def test_masks_are_combined_and_shared_by_all_heads():
    # B == h == T == 3 would expose a mask whose batch axis is matched to the heads.
    rng = np.random.default_rng(2)
    layer = MultiHeadAttention.initialize(6, 3, rng, causal=True, dtype=np.float64)
    x = rng.normal(size=(3, 3, 6))
    valid = padding_mask([3, 1, 2])
    extra = rng.random((3, 3, 3)) < 0.7
    result = layer(x, key_padding_mask=valid, attention_mask=extra)
    mask = causal_mask(3) & valid[:, np.newaxis, :] & extra
    output, weights = per_head_reference(layer, x, x, mask)
    np.testing.assert_allclose(result.output, output, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_weights_are_normalised_per_head_and_masked_exactly(dtype):
    rng = np.random.default_rng(3)
    layer = MultiHeadAttention.initialize(16, 4, rng, dtype=dtype)
    x = rng.normal(size=(2, 9, 16)).astype(dtype)
    valid = padding_mask([9, 4])
    output, weights = layer(x, key_padding_mask=valid)
    assert output.dtype == dtype and weights.dtype == dtype
    np.testing.assert_array_equal(weights[1, :, :, 4:], 0.0)
    np.testing.assert_allclose(
        weights.sum(axis=-1, dtype=np.float64), 1.0, atol=16 * np.finfo(dtype).eps
    )


def test_parameter_count():
    rng = np.random.default_rng(0)
    layer = MultiHeadAttention.initialize(32, 4, rng, d_source=20, d_k=6, d_v=5, bias=True)
    weights = 32 * 24 + 20 * 24 + 20 * 20 + 20 * 32
    assert layer.num_parameters == weights + 24 + 24 + 20 + 32
    assert MultiHeadAttention.initialize(32, 4, rng).num_parameters == 4 * 32 * 32


@pytest.mark.parametrize("dtype", DTYPES)
def test_causal_outputs_do_not_depend_on_future_tokens(dtype):
    rng = np.random.default_rng(4)
    layer = MultiHeadAttention.initialize(12, 3, rng, causal=True, bias=True, dtype=dtype)
    x = rng.normal(size=(8, 12)).astype(dtype)
    reference = layer(x)
    np.testing.assert_array_equal(np.triu(reference.weights, k=1), 0.0)
    for t in range(7):
        altered = x.copy()
        altered[t + 1 :] = 10 * rng.normal(size=altered[t + 1 :].shape)
        output = layer(altered).output
        np.testing.assert_array_equal(output[: t + 1], reference.output[: t + 1])
        assert not np.array_equal(output[t + 1 :], reference.output[t + 1 :])


def test_fully_masked_query_returns_the_output_bias():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 4))
    mask = np.array([[True] * 3, [False] * 3, [True] * 3])
    projection = QKVProjection.initialize(4, 4, 4, 4, rng, dtype=np.float64)
    bias = np.array([1.0, -2.0, 3.0, 0.5])
    for b, expected in ((None, np.zeros(4)), (bias, bias)):
        layer = MultiHeadAttention(projection, linear(np.eye(4), b), 2)
        output, weights = layer(x, attention_mask=mask)
        np.testing.assert_array_equal(output[1], expected)
        np.testing.assert_array_equal(weights[:, 1], 0.0)


def test_unbatched_and_broadcast_inputs_match_the_batched_result():
    rng = np.random.default_rng(6)
    layer = MultiHeadAttention.initialize(12, 3, rng, dtype=np.float64)
    x, source = rng.normal(size=(4, 5, 12)), rng.normal(size=(7, 12))
    batched = layer(x, source)
    assert batched.weights.shape == (4, 3, 5, 7)
    for i in range(4):
        single = layer(x[i], source)
        np.testing.assert_allclose(batched.output[i], single.output, rtol=1e-11)
        np.testing.assert_allclose(batched.weights[i], single.weights, rtol=1e-12)


def test_initialisation():
    def create(dtype=np.float64):
        return MultiHeadAttention.initialize(
            512, 8, np.random.default_rng(7), bias=True, dtype=dtype
        )

    layer = create()
    p = layer.projection
    matrices = [m.weight for m in (p.query, p.key, p.value, layer.output_projection)]
    for matrix, repeated in zip(
        matrices,
        [m.weight for m in (*vars(create().projection).values(), create().output_projection)],
    ):
        assert matrix.shape == (512, 512)
        np.testing.assert_array_equal(matrix, repeated)
        # Var = 2 / (d_in + d_out) of the joint matrix; see test_projections for the
        # standard error, here sqrt(0.8 / 512^2) = 0.17 %, of which five are allowed.
        np.testing.assert_allclose(matrix.var(), 2 / 1024, rtol=0.009)
    np.testing.assert_array_equal(layer.output_projection.bias, 0.0)
    assert create(np.float16).output_projection.weight.dtype == np.float16


@pytest.mark.parametrize(
    ("given", "d_k", "d_v"),
    [({}, 4, 4), ({"d_k": 3}, 3, 4), ({"d_v": 5}, 4, 5), ({"d_k": 3, "d_v": 5}, 3, 5)],
)
def test_head_dimensions_default_independently(given, d_k, d_v):
    layer = MultiHeadAttention.initialize(8, 2, np.random.default_rng(0), **given)
    assert layer.projection.key.d_out == 2 * d_k
    assert layer.projection.value.d_out == 2 * d_v
    assert layer.output_projection.d_out == 8


def test_invalid_configuration_raises():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="d_model=10 is not divisible"):
        MultiHeadAttention.initialize(10, 4, rng)
    assert MultiHeadAttention.initialize(10, 4, rng, d_k=3, d_v=2).num_heads == 4
    with pytest.raises(ValueError, match="num_heads must be positive"):
        MultiHeadAttention.initialize(8, 0, rng)
    with pytest.raises(TypeError):
        MultiHeadAttention.initialize(8, 2.0, rng)

    def projection(d_k, d_v):
        return QKVProjection.initialize(8, 8, d_k, d_v, rng, dtype=np.float64)

    with pytest.raises(ValueError, match="key projection width 6"):
        MultiHeadAttention(projection(6, 8), linear(np.eye(8)), 4)
    with pytest.raises(ValueError, match="value projection width 6"):
        MultiHeadAttention(projection(8, 6), linear(np.eye(6)), 4)
    with pytest.raises(ValueError, match="concatenated heads of width 8"):
        MultiHeadAttention(projection(8, 8), linear(np.eye(4)), 4)
    with pytest.raises(TypeError, match="share one dtype"):
        MultiHeadAttention(
            projection(8, 8), LinearProjection(np.eye(8, dtype=np.float32)), 4
        )


def test_invalid_calls_raise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 8))
    causal = MultiHeadAttention.initialize(8, 2, rng, causal=True, dtype=np.float64)
    with pytest.raises(ValueError, match="only defined for self-attention"):
        causal(x, x)
    layer = MultiHeadAttention.initialize(8, 2, rng, dtype=np.float64)
    # A mask with a head axis, or with a batch axis the input lacks, is rejected.
    with pytest.raises(ValueError, match="not broadcastable"):
        layer(x, attention_mask=np.ones((2, 5, 5), dtype=bool))
    with pytest.raises(TypeError, match="must be boolean"):
        layer(x, attention_mask=np.ones((5, 5)))
    with pytest.raises(ValueError, match="x contains NaN"):
        layer(np.full((5, 8), np.nan))
