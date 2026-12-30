import tracemalloc

import numpy as np
import pytest

from attention import (
    CachedAttention,
    KVCache,
    MultiHeadAttention,
    SlidingKVCache,
    SlidingWindowAttention,
)

SHAPE = (2, 3, 4, 5)
DTYPES = (np.float16, np.float32, np.float64)


def tokens(rng, count, dtype=np.float32):
    batch, heads, d_k, d_v = SHAPE
    return (
        rng.normal(size=(batch, heads, count, d_k)).astype(dtype),
        rng.normal(size=(batch, heads, count, d_v)).astype(dtype),
        rng.random((batch, count)) < 0.7,
    )


def split(arrays, part):
    key, value, valid = arrays
    return key[:, :, part], value[:, :, part], valid[:, part]


@pytest.mark.parametrize("window", [1, 2, 5, 40])
@pytest.mark.parametrize("chunks", [[1] * 23, [3] * 7 + [2], [23], [4, 12, 1, 6]])
def test_ring_holds_the_last_tokens(rng, window, chunks):
    """After every append the content must equal the tail of the whole sequence."""
    start_position = 100
    sequence = tokens(rng, 23)
    cache = SlidingKVCache(*SHAPE, window_size=window, start_position=start_position)
    stop = 0
    for size in chunks:
        cache.append(*split(sequence, slice(stop, stop + size)))
        stop += size
        first = max(0, stop - window)
        assert (cache.length, cache.evicted) == (stop - first, first)
        assert cache.position == start_position + stop
        absolute = np.arange(first, stop)
        np.testing.assert_array_equal(cache.positions, start_position + absolute)
        for actual, expected in zip(cache.chronological(), split(sequence, absolute)):
            np.testing.assert_array_equal(actual, expected)

        slots = cache.slot_positions - start_position
        np.testing.assert_array_equal(np.sort(slots), absolute)
        np.testing.assert_array_equal(slots % window, np.arange(cache.length))
        for actual, expected in zip(cache.physical(), split(sequence, slots)):
            np.testing.assert_array_equal(actual, expected)


def test_partial_chronological_access(rng):
    sequence = tokens(rng, 9)
    cache = SlidingKVCache(*SHAPE, window_size=5)
    cache.append(*sequence)
    for count in range(6):
        for actual, expected in zip(
            cache.chronological(count), split(sequence, slice(9 - count, 9))
        ):
            np.testing.assert_array_equal(actual, expected)
    for count in (-1, 6):
        with pytest.raises(ValueError, match=r"\[0, 5\]"):
            cache.chronological(count)


def test_memory_is_bounded_by_the_window(rng):
    ring = SlidingKVCache(*SHAPE, window_size=8)
    full = KVCache(*SHAPE, capacity=8, growth_factor=2)
    per_token = 2 * 3 * (4 + 5) * 4
    key, value, valid = tokens(rng, 1)
    allocated = ring.allocated_nbytes
    tracemalloc.start()
    try:
        for step in range(1, 501):
            ring.append(key, value, valid)
            assert ring.nbytes == min(step, 8) * per_token
            assert ring.allocated_nbytes == allocated == 8 * per_token
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    for _ in range(500):
        full.append(key, value, valid)
    assert peak < 20 * per_token
    assert full.nbytes == 500 * per_token > 60 * ring.nbytes


def test_reset_and_reuse(rng):
    cache = SlidingKVCache(*SHAPE, window_size=4)
    cache.append(*tokens(rng, 7))
    cache.reset(3)
    assert (cache.length, cache.evicted, cache.position, cache.nbytes) == (0, 0, 3, 0)
    sequence = tokens(rng, 3)
    cache.append(*sequence)
    for actual, expected in zip(cache.chronological(), sequence):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(cache.positions, [3, 4, 5])


def test_views_are_read_only_and_errors_change_nothing(rng):
    cache = SlidingKVCache(*SHAPE, window_size=4)
    sequence = tokens(rng, 6)
    cache.append(*sequence)
    for view in (*cache.physical(), *cache.chronological(2)):
        with pytest.raises(ValueError, match="read-only"):
            view[...] = 0
    key, value, valid = tokens(rng, 1)
    for bad in ((key, value[..., :4], valid), (key, value, valid[:, :0]), (key * np.nan, value)):
        with pytest.raises(ValueError):
            cache.append(*bad)
    with pytest.raises(TypeError):
        cache.append(key.astype(np.float64), value, valid)
    for actual, expected in zip(cache.chronological(), split(sequence, slice(2, 6))):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="capacity must be positive"):
        SlidingKVCache(*SHAPE, window_size=0)


# Attention with the ring buffer against the local sliding-window implementation


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("window", [1, 2, 7, 50])
@pytest.mark.parametrize("chunks", [[1] * 40, [40], [13] + [1] * 27, [3, 9, 1, 1, 8, 18]])
def test_decoding_equals_local_sliding_window(rng, dtype, window, chunks):
    layer = SlidingWindowAttention(
        MultiHeadAttention.initialize(12, 3, rng, d_v=5, causal=True, bias=True, dtype=dtype),
        window,
    )
    x = rng.normal(size=(2, 40, 12)).astype(dtype)
    valid = rng.random((2, 40)) < 0.8
    valid[0, :5] = False  # left padding: queries without any key
    expected = layer(x, key_padding_mask=valid)
    cached = CachedAttention(layer)
    cache = cached.new_cache(2, start_position=17)
    start = 0
    eps = np.finfo(dtype).eps
    for size in chunks:
        part = slice(start, start + size)
        result = cached.decode(x[:, part], cache, key_padding_mask=valid[:, part],
                               return_weights=True)
        for actual, reference in (
            (result.output, expected.output[:, part]),
            (result.weights, expected.weights[:, :, part]),
        ):
            assert actual.dtype == dtype and actual.shape == reference.shape
            scale = np.abs(reference).max(initial=1.0)
            assert np.abs(actual - reference).max() <= 16 * eps * scale
        start += size
    assert cache.position == 17 + 40 and cache.capacity == window


def test_evicted_tokens_have_no_influence(rng):
    layer = SlidingWindowAttention(MultiHeadAttention.initialize(8, 2, rng, causal=True), 4)
    cached = CachedAttention(layer)
    x = rng.normal(size=(1, 20, 8)).astype(np.float32)
    y = x.copy()
    y[:, :10] = 5.0
    outputs = []
    for sequence in (x, y):
        cache = cached.new_cache(1)
        cached.prefill(sequence[:, :9], cache)
        outputs.append([cached.decode(sequence[:, [t]], cache).output for t in range(9, 20)])
    differs = [not np.array_equal(a, b) for a, b in zip(*outputs)]
    # Token 9 is the last changed one and leaves the window of query 13.
    assert differs == [True] * 4 + [False] * 7


@pytest.mark.parametrize("size", [1, 3, 9])
def test_failed_decoding_restores_the_ring(rng, size):
    layer = MultiHeadAttention.initialize(8, 2, rng, causal=True)
    cached = CachedAttention(SlidingWindowAttention(layer, 5))
    x = rng.normal(size=(1, 7 + size, 8)).astype(np.float32)
    cache = cached.new_cache(1)
    cached.prefill(x[:, :7], cache)
    before = [a.copy() for a in cache.chronological()]
    with pytest.raises(FloatingPointError):
        cached.decode(np.full((1, size, 8), 1e25, np.float32), cache)
    assert (cache.length, cache.position) == (5, 7)
    for actual, expected in zip(cache.chronological(), before):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(
        cached.decode(x[:, 7:], cache).output, cached.attention(x).output[:, 7:], atol=1e-6
    )
