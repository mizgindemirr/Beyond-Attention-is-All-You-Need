"""Tests for the dense and the local sliding-window implementation."""

import tracemalloc

import numpy as np
import pytest

from attention import (
    MultiHeadAttention,
    SlidingWindowAttention,
    band_to_dense,
    causal_mask,
    expand_key_padding_mask,
    padding_mask,
    scaled_dot_product_attention,
    sliding_window_attention,
    sliding_window_attention_dense,
    sliding_window_mask,
)
from tests.reference import reference_attention

DTYPES = [np.float16, np.float32, np.float64]


def random_qkv(seed=0, batch=(), t=12, d_k=4, d_v=3, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return tuple(
        rng.normal(size=(*batch, t, d)).astype(dtype) for d in (d_k, d_k, d_v)
    )


def test_mask_values():
    np.testing.assert_array_equal(
        sliding_window_mask(4, 2, causal=True),
        [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]],
    )
    np.testing.assert_array_equal(
        sliding_window_mask(4, 2, causal=False),
        [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1], [0, 0, 1, 1]],
    )
    np.testing.assert_array_equal(sliding_window_mask(5, 5, causal=True), causal_mask(5))
    assert sliding_window_mask(5, 8, causal=False).all()


def test_hand_computed_moving_average():
    # Zero queries give equal scores, so the output averages the existing window.
    value = np.array([[1.0], [3.0], [8.0], [4.0]])
    zeros = np.zeros((4, 2))
    causal = sliding_window_attention(zeros, zeros, value, 2, causal=True)
    np.testing.assert_allclose(causal.output, [[1.0], [2.0], [5.5], [6.0]], rtol=1e-15)
    np.testing.assert_allclose(
        causal.weights, [[0, 1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], rtol=1e-15
    )
    both = sliding_window_attention(zeros, zeros, value, 2, causal=False)
    np.testing.assert_allclose(both.output, [[2.0], [4.0], [5.0], [6.0]], rtol=1e-15)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("window", "causal"),
    [(1, True), (2, True), (5, True), (12, True), (30, True), (2, False), (6, False), (40, False)],
)
@pytest.mark.parametrize("padded", [False, True])
def test_local_equals_dense(dtype, window, causal, padded):
    operands = random_qkv(batch=(3,), dtype=dtype)
    valid = padding_mask([12, 5, 0]) if padded else None
    local, dense = (
        f(*operands, window, causal=causal, key_padding_mask=valid)
        for f in (sliding_window_attention, sliding_window_attention_dense)
    )
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(
        band_to_dense(local.weights, window, causal=causal), dense.weights, atol=8 * eps
    )
    np.testing.assert_allclose(local.output, dense.output, atol=16 * eps)
    assert local.output.dtype == local.weights.dtype == dtype


@pytest.mark.parametrize("causal", [True, False])
def test_both_match_the_loop_reference(causal):
    query, key, value = random_qkv(t=9)
    left, right = (3, 0) if causal else (2, 2)
    valid = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)
    mask = np.array(
        [[-left <= s - t <= right and valid[s] for s in range(9)] for t in range(9)]
    )
    output, weights = reference_attention(query, key, value, mask)
    arguments = dict(window_size=4, causal=causal, key_padding_mask=valid)
    dense = sliding_window_attention_dense(query, key, value, **arguments)
    local = sliding_window_attention(query, key, value, **arguments)
    np.testing.assert_allclose(dense.weights, weights, rtol=1e-13)
    np.testing.assert_allclose(dense.output, output, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(local.output, output, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("causal", [True, False])
def test_window_covering_the_sequence_equals_full_attention(causal):
    query, key, value = random_qkv()
    local = sliding_window_attention(query, key, value, 24, causal=causal)
    full = scaled_dot_product_attention(
        query, key, value, causal_mask(12) if causal else None
    )
    np.testing.assert_allclose(local.output, full.output, rtol=1e-11, atol=1e-15)


@pytest.mark.parametrize("causal", [True, False])
def test_receptive_field(causal):
    query, key, value = random_qkv(t=20)
    before = sliding_window_attention(query, key, value, 4, causal=causal).output
    value = value.copy()
    value[10] += 1.0
    after = sliding_window_attention(query, key, value, 4, causal=causal).output
    changed = np.nonzero((before != after).any(axis=-1))[0]
    np.testing.assert_array_equal(changed, range(10, 14) if causal else range(8, 13))


@pytest.mark.parametrize("dtype", DTYPES)
def test_rows_are_normalised_or_empty(dtype):
    query, key, value = random_qkv(t=12, dtype=dtype)
    valid = np.ones(12, dtype=bool)
    valid[3:8] = False
    output, weights = sliding_window_attention(
        query, key, value, 3, causal=True, key_padding_mask=valid
    )
    empty = np.isin(np.arange(12), [5, 6, 7])  # windows {3..5}, {4..6}, {5..7}
    sums = weights.sum(axis=-1, dtype=float)
    np.testing.assert_array_equal(sums[empty], 0.0)
    np.testing.assert_allclose(sums[~empty], 1.0, atol=4 * np.finfo(dtype).eps)
    np.testing.assert_array_equal(output[empty], 0.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batched", [True, False])
def test_layer_local_equals_dense(dtype, causal, batched):
    rng = np.random.default_rng(1)
    attention = MultiHeadAttention.initialize(16, 4, rng, causal=causal, dtype=dtype)
    x = rng.normal(size=(4, 11, 16) if batched else (11, 16)).astype(dtype)
    valid = padding_mask([11, 7, 3, 1]) if batched else padding_mask(7, max_length=11)
    local = SlidingWindowAttention(attention, 4)(x, key_padding_mask=valid)
    dense = SlidingWindowAttention(attention, 4, local=False)(x, key_padding_mask=valid)
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(local.output, dense.output, atol=16 * eps)
    np.testing.assert_allclose(
        band_to_dense(local.weights, 4, causal=causal), dense.weights, atol=8 * eps
    )
    masked = attention(
        x,
        key_padding_mask=valid,
        attention_mask=sliding_window_mask(11, 4, causal=causal),
    )
    np.testing.assert_allclose(dense.output, masked.output, atol=8 * eps)
    assert SlidingWindowAttention(attention, 4).num_parameters == attention.num_parameters


def test_local_memory_is_linear_in_the_sequence_length():
    def peak(length):
        operands = random_qkv(t=length, d_k=16, d_v=16, dtype=np.float32)
        tracemalloc.start()
        sliding_window_attention(*operands, 32, causal=True)
        result = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return result

    small, large = peak(2048), peak(8192)
    assert 3.5 < large / small < 4.2
    assert large < 8192**2  # below one byte per entry of a T x T matrix


def test_scale_broadcasting_and_empty_sequences():
    query, key, value = random_qkv(batch=(3,))
    shared = sliding_window_attention(query, key[0], value[0], 4, causal=False, scale=0.7)
    dense = sliding_window_attention_dense(
        query, key[0], value[0], 4, causal=False, scale=0.7
    )
    np.testing.assert_allclose(shared.output, dense.output, rtol=1e-11, atol=1e-15)
    empty = sliding_window_attention(
        *(a[:, :0] for a in (query, key, value)), 4, causal=False
    )
    assert empty.output.shape == (3, 0, 3) and empty.weights.shape == (3, 0, 5)


def test_overflowing_scores_raise_only_inside_the_window():
    query, key = np.ones((4, 1), np.float32), np.ones((4, 1), np.float32)
    query[0], key[3] = 1e30, 1e30
    value = np.ones((4, 1), np.float32)
    sliding_window_attention(query, key, value, 2, causal=True)
    with pytest.raises(FloatingPointError, match="scores overflowed"):
        sliding_window_attention(query, key, value, 6, causal=False)


def test_invalid_arguments_raise():
    query, key, value = random_qkv()
    for f in (sliding_window_attention, sliding_window_attention_dense):
        for window, causal in ((0, True), (3, False), (0, False)):
            with pytest.raises(ValueError, match="window_size must be"):
                f(query, key, value, window, causal=causal)
        with pytest.raises(ValueError, match="equal sequence lengths"):
            f(query[:-1], key, value, 4, causal=True)
        with pytest.raises(ValueError, match="last dimension"):
            f(query[:, :-1], key, value, 4, causal=True)
        with pytest.raises(TypeError, match="share one dtype"):
            f(query.astype(np.float32), key, value, 4, causal=True)
        with pytest.raises(ValueError, match="broadcast"):
            f(query, key, value, 4, causal=True, key_padding_mask=np.ones(5, dtype=bool))
        with pytest.raises(TypeError, match="must be boolean"):
            f(query, key, value, 4, causal=True, key_padding_mask=np.ones(12))
        with pytest.raises(ValueError, match="contains NaN"):
            f(query, key, value * np.nan, 4, causal=True)
        with pytest.raises(ValueError, match="scale must be"):
            f(query, key, value, 4, causal=True, scale=0.0)
    with pytest.raises(TypeError):
        sliding_window_attention(query, key, value, 4.0, causal=True)
    with pytest.raises(ValueError, match="weights must have shape"):
        band_to_dense(np.ones((5, 4)), 4, causal=False)
    attention = MultiHeadAttention.initialize(8, 2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="must be even"):
        SlidingWindowAttention(attention, 5)
    assert expand_key_padding_mask(np.ones((2, 5), dtype=bool)).shape == (2, 1, 5)
