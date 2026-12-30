"""Tests of the local backward pass of sliding-window attention."""

import tracemalloc

import numpy as np
import pytest

from attention import MultiHeadAttention, SlidingWindowAttention, band_to_dense, padding_mask
from attention.backward import (
    scaled_dot_product_attention_backward,
    sliding_window_attention_backward,
    sliding_window_attention_dense_forward,
    sliding_window_attention_forward,
    sliding_window_layer_backward,
    sliding_window_layer_forward,
)
from attention.backward.sliding_window import transpose_band
from attention.sliding_window import window_extent

DTYPES = [np.float16, np.float32, np.float64]
WINDOWS = [(True, w) for w in (1, 2, 5, 9, 20)] + [(False, w) for w in (2, 4, 18)]


def random_problem(seed, length=9, batch=(2,), dtype=np.float64):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(*batch, length, d)).astype(dtype) for d in (4, 4, 3, 3)]


def both(q, k, v, upstream, window, causal, **options):
    result, context = sliding_window_attention_forward(q, k, v, window, causal=causal, **options)
    local = sliding_window_attention_backward(context, upstream)
    dense_result, context = sliding_window_attention_dense_forward(
        q, k, v, window, causal=causal, **options
    )
    np.testing.assert_allclose(result.output, dense_result.output, atol=1e-13)
    return local, scaled_dot_product_attention_backward(context, upstream)


@pytest.mark.parametrize(("causal", "window"), WINDOWS)
def test_transpose_band_matches_dense_transpose(causal, window):
    left, right = window_extent(window, causal)
    length, width = 7, left + right + 1
    band = np.random.default_rng(0).normal(size=(2, length, width))
    keys = np.arange(length)[:, None] - left + np.arange(width)
    band[:, (keys < 0) | (keys >= length)] = 0  # elements that do not exist
    dense = band_to_dense(band, window, causal=causal)
    transposed = transpose_band(band, left, right)
    for s in range(length):
        for i in range(width):
            t = s - right + i
            expected = dense[:, t, s] if 0 <= t < length else 0.0
            np.testing.assert_array_equal(transposed[:, s, i], expected)
    np.testing.assert_array_equal(transpose_band(transposed, right, left), band)


@pytest.mark.parametrize(("causal", "window"), WINDOWS)
@pytest.mark.parametrize("scale", [None, 1.7])
def test_local_equals_dense(causal, window, scale):
    problem = random_problem(1)
    local, dense = both(*problem, window, causal, scale=scale)
    for name in ("query", "key", "value"):
        np.testing.assert_allclose(getattr(local, name), getattr(dense, name), atol=1e-13)
    scores = band_to_dense(local.scores, window, causal=causal)
    np.testing.assert_allclose(scores, dense.scores, atol=1e-13)


@pytest.mark.parametrize("length", [1, 2, 3])
@pytest.mark.parametrize(("causal", "window"), WINDOWS)
def test_short_sequences(length, causal, window):
    local, dense = both(*random_problem(2, length), window, causal)
    for name in ("query", "key", "value"):
        np.testing.assert_allclose(getattr(local, name), getattr(dense, name), atol=1e-13)


@pytest.mark.parametrize(("causal", "window"), WINDOWS)
def test_padding_and_fully_masked_rows(causal, window):
    # Interior padding produces empty windows for small w.
    valid = np.ones((2, 9), dtype=bool)
    valid[0, 5:] = False
    valid[1, 2:5] = False
    local, dense = both(*random_problem(3), window, causal, key_padding_mask=valid)
    for name in ("query", "key", "value"):
        np.testing.assert_allclose(getattr(local, name), getattr(dense, name), atol=1e-13)
    assert (local.key[~valid] == 0).all() and (local.value[~valid] == 0).all()
    empty = (dense.scores == 0).all(axis=-1) & (window <= 2)
    assert (local.query[empty] == 0).all()
    if causal and window == 1:
        assert (local.query == 0).all()  # a single key has weight one, whatever the score


def test_overlapping_windows_accumulate():
    # Equal scores and G = 1: dV_s is the sum of the weights of key s in all windows.
    length, window = 6, 3
    zeros, ones = np.zeros((length, 2)), np.ones((length, 1))
    _, context = sliding_window_attention_forward(zeros, zeros, ones, window, causal=True)
    gradient = sliding_window_attention_backward(context, ones)
    expected = [1 + 1 / 2 + 1 / 3, 1 / 2 + 2 / 3, 1, 1, 2 / 3, 1 / 3]
    np.testing.assert_allclose(gradient.value[:, 0], expected, rtol=1e-14)


@pytest.mark.parametrize(
    "batches",
    [
        ((), (3,), (3,)),
        ((3,), (), ()),
        ((3,), (3,), ()),
        ((), (), (3,)),
        ((2, 3), (1, 3), (2, 1)),
    ],
)
def test_broadcast_operands(batches):
    rng = np.random.default_rng(4)
    q, k, v = (rng.normal(size=(*b, 9, d)) for b, d in zip(batches, (4, 4, 3)))
    upstream = rng.normal(size=(*np.broadcast_shapes(*batches), 9, 3))
    local, dense = both(q, k, v, upstream, 4, False)
    for name, operand in (("query", q), ("key", k), ("value", v)):
        assert getattr(local, name).shape == operand.shape
        np.testing.assert_allclose(getattr(local, name), getattr(dense, name), atol=1e-13)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [True, False])
def test_layer_local_equals_dense(dtype, causal):
    rng = np.random.default_rng(5)
    attention = MultiHeadAttention.initialize(8, 2, rng, causal=causal, bias=True, dtype=dtype)
    x, upstream = rng.normal(size=(2, 2, 12, 8)).astype(dtype)
    valid = padding_mask([12, 5])
    results = []
    for local in (True, False):
        layer = SlidingWindowAttention(attention, 4, local=local)
        plain = layer(x, key_padding_mask=valid)
        result, context = sliding_window_layer_forward(layer, x, key_padding_mask=valid)
        np.testing.assert_array_equal(result.output, plain.output)
        np.testing.assert_array_equal(result.weights, plain.weights)
        results.append(sliding_window_layer_backward(context, upstream))
    a, b = results
    assert a.input.dtype == dtype and a.source is None
    # Sums run over 24 positions; the two implementations order them differently.
    tolerance = 32 * np.finfo(dtype).eps
    pairs = [(a.input, b.input)]
    for name in ("query", "key", "value", "output"):
        pairs += zip(getattr(a, name), getattr(b, name))
    scale = max(np.abs(r).max() for _, r in pairs)
    for left, right in pairs:
        np.testing.assert_allclose(left, right, rtol=0, atol=tolerance * scale)


def test_float16_context_keeps_unrounded_weights():
    q, k, v, _ = random_problem(8, dtype=np.float16)
    result, context = sliding_window_attention_forward(q, k, v, 4, causal=False)
    assert context.weights.dtype == np.float32
    assert (context.weights != result.weights).any()
    np.testing.assert_array_equal(context.weights.astype(np.float16), result.weights)


def test_memory_is_linear_in_the_length():
    def peak(length):
        q, k, v, upstream = random_problem(6, length, batch=(), dtype=np.float32)
        _, context = sliding_window_attention_forward(q, k, v, 16, causal=True)
        tracemalloc.start()
        try:
            sliding_window_attention_backward(context, upstream)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    small, large = peak(2048), peak(8192)
    assert large < 4.5 * small
    assert large < 8192 * 8192  # less than one byte per element of a T x T matrix


@pytest.mark.parametrize("scale", [None, 2.0])
def test_windows_are_never_materialised(scale):
    # A copied window view would hold T * W * d elements, about four times the bound below.
    length, window, d = 256, 64, 64
    rng = np.random.default_rng(9)
    q, k, v, upstream = rng.normal(size=(4, length, d))
    _, context = sliding_window_attention_forward(
        q, k, v, window, causal=True, scale=scale
    )
    tracemalloc.start()
    try:
        sliding_window_attention_backward(context, upstream)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    linear = 8 * length * (window + d)  # O(T (W + d))
    assert peak < 8 * linear < 8 * length * window * d / 3


def test_empty_sequence_and_invalid_arguments():
    empty = np.zeros((2, 0, 4))
    _, context = sliding_window_attention_forward(empty, empty, empty, 3, causal=True)
    gradient = sliding_window_attention_backward(context, empty)
    assert gradient.key.shape == (2, 0, 4) and gradient.scores.shape == (2, 0, 3)
    q, k, v, upstream = random_problem(7)
    _, context = sliding_window_attention_forward(q, k, v, 3, causal=True)
    with pytest.raises(ValueError, match="must have shape"):
        sliding_window_attention_backward(context, upstream[:, 1:])
    with pytest.raises(FloatingPointError, match="overflowed"):
        _, context = sliding_window_attention_forward(
            *(a.astype(np.float16) for a in (q, k, v)), 3, causal=True
        )
        sliding_window_attention_backward(context, np.full((2, 9, 3), 6e4, np.float16))
