"""Mathematical and numerical tests for attention, self-attention and cross-attention."""

import math

import numpy as np
import pytest

from attention import (
    CrossAttention,
    LinearProjection,
    QKVProjection,
    SelfAttention,
    causal_mask,
    dot_product_scores,
    expand_query_padding_mask,
    padding_mask,
    scaled_dot_product_attention,
)

DTYPES = [np.float16, np.float32, np.float64]


def random_qkv(seed=0, batch=(), t=5, s=7, d_k=8, d_v=6, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return tuple(
        rng.normal(size=(*batch, *shape)).astype(dtype)
        for shape in ((t, d_k), (s, d_k), (s, d_v))
    )


def loop_attention(query, key, value, mask):
    """Evaluate Eq. 1 of Vaswani et al. with scalar arithmetic only."""
    t_len, d_k = query.shape
    s_len, d_v = value.shape
    output, weights = np.zeros((t_len, d_v)), np.zeros((t_len, s_len))
    for t in range(t_len):
        allowed = [s for s in range(s_len) if mask[t, s]]
        exponentials = {
            s: math.exp(
                math.fsum(query[t, i] * key[s, i] for i in range(d_k)) / math.sqrt(d_k)
            )
            for s in allowed
        }
        total = math.fsum(exponentials.values())
        for s in allowed:
            weights[t, s] = exponentials[s] / total
        for j in range(d_v):
            output[t, j] = math.fsum(weights[t, s] * value[s, j] for s in allowed)
    return output, weights


# --- Values derived by hand -----------------------------------------------------------


def test_hand_computed_attention():
    # d_k = 4, so sqrt(d_k) = 2. Scores are (2 ln 3, 0) / 2 = (ln 3, 0) and the weights
    # (3, 1) / 4. The output is 3/4 * (4, 0) + 1/4 * (0, 8) = (3, 2).
    query = np.array([[1.0, 0.0, 0.0, 0.0]])
    key = np.array([[2 * np.log(3.0), 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    value = np.array([[4.0, 0.0], [0.0, 8.0]])
    output, weights = scaled_dot_product_attention(query, key, value)
    np.testing.assert_allclose(weights, [[0.75, 0.25]], rtol=1e-15)
    np.testing.assert_allclose(output, [[3.0, 2.0]], rtol=1e-15)

    # Without scaling the scores are (2 ln 3, 0) and the weights (9, 1) / 10.
    output, weights = scaled_dot_product_attention(query, key, value, scale=1.0)
    np.testing.assert_allclose(weights, [[0.9, 0.1]], rtol=1e-15)
    np.testing.assert_allclose(output, [[3.6, 0.8]], rtol=1e-15)


def test_hand_computed_causal_self_attention():
    # Scalar tokens with W_Q = 0 give equal scores, so row t averages tokens 0..t.
    projection = QKVProjection(
        query=LinearProjection(np.array([[0.0]])),
        key=LinearProjection(np.array([[1.0]])),
        value=LinearProjection(np.array([[2.0]])),
    )
    x = np.array([[1.0], [3.0], [8.0]])
    output, weights = SelfAttention(projection, causal=True)(x)
    np.testing.assert_allclose(
        weights, [[1, 0, 0], [1 / 2, 1 / 2, 0], [1 / 3, 1 / 3, 1 / 3]], rtol=1e-15
    )
    np.testing.assert_allclose(output, [[2.0], [4.0], [8.0]], rtol=1e-15)


@pytest.mark.parametrize("seed", range(5))
def test_matches_scalar_loop_reference(seed):
    query, key, value = random_qkv(seed)
    mask = np.random.default_rng(seed + 100).random((5, 7)) < 0.6
    mask[2] = False
    output, weights = scaled_dot_product_attention(query, key, value, mask)
    expected_output, expected_weights = loop_attention(query, key, value, mask)
    np.testing.assert_allclose(weights, expected_weights, rtol=1e-13)
    np.testing.assert_allclose(output, expected_output, rtol=1e-12, atol=1e-15)


# --- Structural properties ------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_rows_sum_to_one_and_masked_weights_are_zero(dtype):
    query, key, value = random_qkv(batch=(4,), t=16, s=16, dtype=dtype)
    mask = np.random.default_rng(1).random((4, 16, 16)) < 0.5
    mask[1, 3] = False
    output, weights = scaled_dot_product_attention(query, key, value, mask)
    valid = mask.any(axis=-1)
    assert not valid.all()
    np.testing.assert_array_equal(weights[~mask], 0.0)
    sums = weights.sum(axis=-1, dtype=np.float64)
    np.testing.assert_allclose(sums[valid], 1.0, atol=16 * np.finfo(dtype).eps)
    np.testing.assert_array_equal(sums[~valid], 0.0)
    np.testing.assert_array_equal(output[~valid], 0.0)


def test_output_lies_in_the_convex_hull_of_values():
    query, key, value = random_qkv(t=50, s=10)
    output, _ = scaled_dot_product_attention(query, key, value)
    assert (output <= value.max(axis=0) + 1e-14).all()
    assert (output >= value.min(axis=0) - 1e-14).all()


def test_joint_permutation_of_keys_and_values_leaves_output_unchanged():
    query, key, value = random_qkv()
    order = np.random.default_rng(2).permutation(7)
    output, weights = scaled_dot_product_attention(query, key, value)
    permuted = scaled_dot_product_attention(query, key[order], value[order])
    np.testing.assert_allclose(permuted.output, output, rtol=1e-12)
    np.testing.assert_allclose(permuted.weights, weights[:, order], rtol=1e-13)


def test_masking_a_key_equals_removing_it():
    query, key, value = random_qkv()
    keep = np.array([True, False, True, True, False, True, True])
    masked = scaled_dot_product_attention(query, key, value, keep[np.newaxis])
    removed = scaled_dot_product_attention(query, key[keep], value[keep])
    np.testing.assert_allclose(masked.output, removed.output, rtol=1e-12)
    np.testing.assert_allclose(masked.weights[:, keep], removed.weights, rtol=1e-13)


def test_scale_is_equivalent_to_rescaling_queries():
    query, key, value = random_qkv(d_k=16)  # sqrt(d_k) = 4 is exact
    scaled = scaled_dot_product_attention(query, key, value)
    unscaled = scaled_dot_product_attention(query / 4.0, key, value, scale=1.0)
    np.testing.assert_allclose(scaled.output, unscaled.output, rtol=1e-12)


# --- Causality ------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_causal_outputs_do_not_depend_on_future_tokens(dtype):
    rng = np.random.default_rng(4)
    layer = SelfAttention.initialize(12, 8, 6, rng, causal=True, dtype=dtype)
    x = rng.normal(size=(9, 12)).astype(dtype)
    reference = layer(x)
    np.testing.assert_array_equal(np.triu(reference.weights, k=1), 0.0)
    for t in range(8):
        altered = x.copy()
        altered[t + 1 :] = 10 * rng.normal(size=altered[t + 1 :].shape)
        result = layer(altered)
        np.testing.assert_array_equal(result.output[: t + 1], reference.output[: t + 1])
        assert not np.array_equal(result.output[t + 1 :], reference.output[t + 1 :])


def test_causal_prefix_equals_attention_on_the_prefix():
    rng = np.random.default_rng(5)
    layer = SelfAttention.initialize(12, 8, 6, rng, causal=True, dtype=np.float64)
    x = rng.normal(size=(9, 12))
    full = layer(x).output
    for t in range(1, 10):
        np.testing.assert_allclose(layer(x[:t]).output, full[:t], rtol=1e-11)


def test_non_causal_outputs_do_depend_on_future_tokens():
    rng = np.random.default_rng(6)
    layer = SelfAttention.initialize(12, 8, 6, rng, dtype=np.float64)
    x = rng.normal(size=(4, 12))
    altered = x.copy()
    altered[-1] += 1.0
    assert not np.allclose(layer(altered).output[0], layer(x).output[0])


# --- Layers ---------------------------------------------------------------------------


def test_layers_equal_explicit_composition():
    rng = np.random.default_rng(7)
    x, source = rng.normal(size=(2, 5, 12)), rng.normal(size=(2, 7, 10))

    cross = CrossAttention.initialize(12, 10, 8, 6, rng, dtype=np.float64)
    w = cross.projection
    valid = padding_mask([7, 3])
    result = cross(x, source, key_padding_mask=valid)
    expected = scaled_dot_product_attention(
        x @ w.query.weight,
        source @ w.key.weight,
        source @ w.value.weight,
        valid[:, np.newaxis, :],
    )
    np.testing.assert_allclose(result.output, expected.output, rtol=1e-13)
    assert result.output.shape == (2, 5, 6) and result.weights.shape == (2, 5, 7)

    layer = SelfAttention.initialize(12, 8, 6, rng, causal=True, dtype=np.float64)
    w = layer.projection
    valid = padding_mask([5, 2])
    extra = np.ones((5, 5), dtype=bool)
    extra[4, 0] = False
    result = layer(x, key_padding_mask=valid, attention_mask=extra)
    expected = scaled_dot_product_attention(
        x @ w.query.weight,
        x @ w.key.weight,
        x @ w.value.weight,
        causal_mask(5) & valid[:, np.newaxis, :] & extra,
    )
    np.testing.assert_allclose(result.output, expected.output, rtol=1e-13)


@pytest.mark.parametrize("dtype", DTYPES)
def test_padding_content_is_irrelevant(dtype):
    rng = np.random.default_rng(8)
    layer = CrossAttention.initialize(12, 10, 8, 6, rng, dtype=dtype)
    x = rng.normal(size=(2, 5, 12)).astype(dtype)
    source = rng.normal(size=(2, 7, 10)).astype(dtype)
    valid = padding_mask([4, 6], max_length=7)
    altered = source.copy()
    altered[~valid] = 100.0
    np.testing.assert_array_equal(
        layer(x, altered, key_padding_mask=valid).output,
        layer(x, source, key_padding_mask=valid).output,
    )


def test_self_attention_rejects_unequal_input_dimensions():
    projection = QKVProjection.initialize(4, 5, 3, 3, np.random.default_rng(0))
    with pytest.raises(ValueError, match="self-attention requires"):
        SelfAttention(projection)


# --- Shapes, batching, determinism ----------------------------------------------------


@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
@pytest.mark.parametrize(("t", "s"), [(1, 1), (1, 7), (5, 1), (5, 7), (7, 5)])
def test_shapes(batch, t, s):
    query, key, value = random_qkv(batch=batch, t=t, s=s)
    output, weights = scaled_dot_product_attention(query, key, value)
    assert output.shape == (*batch, t, 6)
    assert weights.shape == (*batch, t, s)


@pytest.mark.parametrize("dtype", DTYPES)
def test_batched_equals_per_example(dtype):
    query, key, value = random_qkv(batch=(4,), dtype=dtype)
    mask = np.random.default_rng(9).random((4, 5, 7)) < 0.7
    batched = scaled_dot_product_attention(query, key, value, mask)
    tolerance = 16 * np.finfo(dtype).eps  # BLAS kernels may differ between shapes
    for i in range(4):
        single = scaled_dot_product_attention(query[i], key[i], value[i], mask[i])
        np.testing.assert_allclose(batched.output[i], single.output, atol=tolerance)
        np.testing.assert_allclose(batched.weights[i], single.weights, atol=tolerance)


def test_leading_dimensions_broadcast():
    query, _, _ = random_qkv(batch=(3,))
    _, key, value = random_qkv(seed=1)
    result = scaled_dot_product_attention(query, key, value)
    expanded = scaled_dot_product_attention(
        query, np.stack([key] * 3), np.stack([value] * 3)
    )
    np.testing.assert_allclose(result.output, expanded.output, rtol=1e-12)


def test_repeated_calls_and_seeds_are_bitwise_identical():
    def run():
        rng = np.random.default_rng(10)
        layer = SelfAttention.initialize(16, 8, 8, rng, causal=True)
        return layer(rng.normal(size=(2, 20, 16)).astype(np.float32))

    first, second = run(), run()
    np.testing.assert_array_equal(first.output, second.output)
    np.testing.assert_array_equal(first.weights, second.weights)


def test_empty_key_sequence_behaves_like_a_fully_masked_row():
    query, key, value = random_qkv(s=0)
    output, weights = scaled_dot_product_attention(query, key, value)
    assert weights.shape == (5, 0)
    np.testing.assert_array_equal(output, np.zeros((5, 6)))


# --- Numerical behaviour --------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_dtype_is_preserved(dtype):
    output, weights = scaled_dot_product_attention(*random_qkv(dtype=dtype))
    assert output.dtype == dtype and weights.dtype == dtype


def test_float16_accumulates_in_float32():
    # q . k = 64 * 100 * 100 = 640000 exceeds the float16 maximum of 65504.
    query = np.full((1, 64), 100, dtype=np.float16)
    key = np.stack([query[0], query[0]])
    value = np.array([[1.0], [3.0]], dtype=np.float16)
    scores = dot_product_scores(query, key)
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(scores, [[80000.0, 80000.0]])
    output, weights = scaled_dot_product_attention(query, key, value)
    np.testing.assert_array_equal(weights, [[0.5, 0.5]])
    np.testing.assert_array_equal(output, [[2.0]])


def test_float16_result_is_the_rounded_float32_result():
    operands = random_qkv(t=20, s=50, dtype=np.float16)
    half = scaled_dot_product_attention(*operands)
    single = scaled_dot_product_attention(*(a.astype(np.float32) for a in operands))
    np.testing.assert_array_equal(half.output, single.output.astype(np.float16))
    np.testing.assert_array_equal(half.weights, single.weights.astype(np.float16))


@pytest.mark.parametrize("scale", [None, 1.0])
def test_float32_error_is_bounded_by_the_score_conditioning(scale):
    # A score error of eps * kappa, kappa = s * max_j sum_i |q_i k_ji|, enters each
    # weight through the numerator and the denominator of the softmax.
    query, key, value = random_qkv(t=16, s=24, d_k=64, dtype=np.float32)
    exact = scaled_dot_product_attention(
        *(a.astype(np.float64) for a in (query, key, value)), scale=scale
    )
    actual = scaled_dot_product_attention(query, key, value, scale=scale)
    factor = 1 / 8 if scale is None else scale
    kappa = factor * (np.abs(query) @ np.abs(key).T).max(axis=-1, keepdims=True)
    bound = 2 * np.finfo(np.float32).eps * (1 + kappa) * (exact.weights @ np.abs(value))
    assert (np.abs(actual.output - exact.output) <= bound).all()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sign", [1, -1])
def test_large_scores_give_finite_normalised_weights(dtype, sign):
    query = np.full((1, 4), 200, dtype=dtype)
    key = sign * np.array([[200] * 4, [100] * 4], dtype=dtype)
    value = np.array([[1.0], [2.0]], dtype=dtype)
    output, weights = scaled_dot_product_attention(query, key, value)
    np.testing.assert_array_equal(weights, [[1.0, 0.0]] if sign > 0 else [[0.0, 1.0]])
    np.testing.assert_array_equal(output, [[1.0]] if sign > 0 else [[2.0]])


def test_score_overflow_raises_unless_masked():
    query = np.full((1, 4), 1e30, dtype=np.float32)
    key = np.array([[1e30] * 4, [0.0] * 4], dtype=np.float32)
    value = np.ones((2, 1), dtype=np.float32)
    with pytest.raises(FloatingPointError, match="scores overflowed"):
        scaled_dot_product_attention(query, key, value)
    result = scaled_dot_product_attention(
        query, key, value, np.array([[False, True]])
    )
    np.testing.assert_array_equal(result.weights, [[0.0, 1.0]])


def test_score_is_finite_if_only_the_unscaled_product_overflows():
    # 1024 * 3e18 * 1.5e17 = 4.6e38 exceeds float32, but divided by 32 it is 1.44e37.
    query = np.full((1, 1024), 3e18, dtype=np.float32)
    key = np.stack([np.full(1024, 1.5e17), np.zeros(1024)]).astype(np.float32)
    np.testing.assert_allclose(
        dot_product_scores(query, key), [[1.44e37, 0.0]], rtol=1e-5
    )
    result = scaled_dot_product_attention(query, key, np.array([[2.0], [1.0]], np.float32))
    np.testing.assert_array_equal(result.output, [[2.0]])


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_scale_multiplies_the_scores(scale):
    query, key, _ = random_qkv()
    np.testing.assert_allclose(
        dot_product_scores(query, key, scale=scale), scale * (query @ key.T), rtol=1e-12
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sign", [1, -1])
def test_values_at_the_dtype_limit_do_not_overflow(dtype, sign):
    # The exact output equals the common value. Rounded weights may sum to 1 + eps,
    # which must not turn a representable convex combination into infinity.
    limit = sign * np.finfo(dtype).max
    for s in range(1, 40):
        query, key, _ = random_qkv(seed=s, s=s, dtype=dtype)
        output = scaled_dot_product_attention(query, key, np.full((s, 2), limit, dtype)).output
        np.testing.assert_allclose(output, limit, rtol=8 * np.finfo(dtype).eps)


def test_query_padding_is_independent_of_key_padding():
    layer = SelfAttention.initialize(12, 8, 6, np.random.default_rng(11), dtype=np.float64)
    x = np.random.default_rng(12).normal(size=(2, 5, 12))
    valid = padding_mask([5, 3])
    keys_only = layer(x, key_padding_mask=valid)
    both = layer(
        x, key_padding_mask=valid, attention_mask=expand_query_padding_mask(valid)
    )
    # Key padding alone still computes outputs at padded query positions.
    np.testing.assert_allclose(keys_only.weights.sum(axis=-1), 1.0, rtol=1e-14)
    np.testing.assert_array_equal(both.output[~valid], 0.0)
    np.testing.assert_array_equal(both.output[valid], keys_only.output[valid])


# --- Invalid input --------------------------------------------------------------------


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_non_finite_operands_raise_even_if_masked(bad, position):
    operands = list(random_qkv())
    operands[position][0, 0] = bad
    mask = np.ones((5, 7), dtype=bool)
    mask[:, 0] = False
    name = ("query", "key", "value")[position]
    with pytest.raises(ValueError, match=f"{name} contains NaN or infinite"):
        scaled_dot_product_attention(*operands, mask)


@pytest.mark.parametrize(
    ("q", "k", "v", "message"),
    [
        ((5, 8), (7, 9), (7, 6), "last dimension"),
        ((5, 0), (7, 0), (7, 6), "last dimension"),
        ((5, 8), (7, 8), (6, 6), "share the length"),
        ((8,), (7, 8), (7, 6), "query must have shape"),
        ((5, 8), (8,), (7, 6), "key must have shape"),
        ((5, 8), (7, 8), (7,), "value must have shape"),
        ((2, 5, 8), (3, 7, 8), (3, 7, 6), "batch dimensions"),
        ((2, 5, 8), (2, 7, 8), (3, 7, 6), "batch dimensions"),
    ],
)
def test_invalid_shapes_raise(q, k, v, message):
    with pytest.raises(ValueError, match=message):
        scaled_dot_product_attention(np.zeros(q), np.zeros(k), np.zeros(v))


def test_invalid_mask_raises():
    query, key, value = random_qkv()
    with pytest.raises(ValueError, match="not broadcastable"):
        scaled_dot_product_attention(query, key, value, np.ones((7, 5), dtype=bool))
    with pytest.raises(ValueError, match="not broadcastable"):
        scaled_dot_product_attention(query, key, value, np.ones((2, 5, 7), dtype=bool))
    with pytest.raises(TypeError, match="must be boolean"):
        scaled_dot_product_attention(query, key, value, np.ones((5, 7)))


def test_mixed_dtypes_raise():
    query, key, value = random_qkv()
    with pytest.raises(TypeError, match="share one dtype"):
        scaled_dot_product_attention(query.astype(np.float32), key, value)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf])
def test_invalid_scale_raises(scale):
    with pytest.raises(ValueError, match="scale must be"):
        scaled_dot_product_attention(*random_qkv(), scale=scale)
