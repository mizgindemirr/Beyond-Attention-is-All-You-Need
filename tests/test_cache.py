import tracemalloc

import numpy as np
import pytest

from attention import KVCache

DTYPES = (np.float16, np.float32, np.float64)
SHAPE = (2, 3, 4, 5)  # B, g, d_k, d_v


def tokens(rng, count, dtype=np.float32, shape=SHAPE):
    batch, heads, d_k, d_v = shape
    return (
        rng.normal(size=(batch, heads, count, d_k)).astype(dtype),
        rng.normal(size=(batch, heads, count, d_v)).astype(dtype),
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("growth", [None, 1.01, 2.0])
@pytest.mark.parametrize("chunks", [[12], [1] * 12, [5, 1, 0, 6]])
def test_append_stores_all_tokens_in_order(rng, dtype, growth, chunks):
    key, value = tokens(rng, 12, dtype)
    valid = rng.random((2, 12)) < 0.5
    cache = KVCache(*SHAPE, capacity=12 if growth is None else 1, growth_factor=growth, dtype=dtype)
    start = 0
    for size in chunks:
        part = slice(start, start + size)
        cache.append(key[:, :, part], value[:, :, part], valid[:, part])
        start += size
        assert cache.length == cache.position == start
        np.testing.assert_array_equal(cache.keys, key[:, :, :start])
        np.testing.assert_array_equal(cache.values, value[:, :, :start])
        np.testing.assert_array_equal(cache.valid, valid[:, :start])
    assert cache.keys.dtype == cache.values.dtype == cache.dtype == dtype
    np.testing.assert_array_equal(cache.valid_lengths, valid.sum(axis=1))


def test_logical_size_and_allocated_capacity_differ(rng):
    cache = KVCache(*SHAPE, capacity=100, dtype=np.float16)
    cache.append(*tokens(rng, 7, np.float16))
    per_token = 2 * 3 * (4 + 5) * 2
    assert (cache.length, cache.capacity) == (7, 100)
    assert cache.nbytes == cache.keys.nbytes + cache.values.nbytes == 7 * per_token
    assert cache.allocated_nbytes == 100 * per_token
    assert cache.mask_nbytes == 2 * 100
    assert (cache.batch_size, cache.num_kv_heads, cache.d_k, cache.d_v) == SHAPE


def test_preallocated_append_does_not_allocate_buffers(rng):
    cache = KVCache(1, 8, 64, 64, capacity=1000)
    token = tokens(rng, 1, shape=(1, 8, 64, 64))
    buffers = cache._keys, cache._values
    tracemalloc.start()
    try:
        for _ in range(1000):
            cache.append(*token)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5 * cache.token_nbytes < cache.allocated_nbytes / 100
    assert cache._keys is buffers[0] and cache._values is buffers[1]


@pytest.mark.parametrize("factor", [1.25, 1.5, 2.0])
def test_geometric_growth_copies_a_linear_number_of_tokens(rng, factor):
    count, token = 3000, tokens(rng, 1, shape=(1, 1, 1, 1))
    cache = KVCache(1, 1, 1, 1, capacity=1, growth_factor=factor)
    copied = reallocations = 0
    for _ in range(count):
        length, capacity = cache.length, cache.capacity
        cache.append(*token)
        if cache.capacity != capacity:
            copied += length
            reallocations += 1
        assert cache.capacity <= max(factor * cache.length + 1, 1)
    assert copied < count * factor / (factor - 1)
    assert reallocations < 2 + 1.5 * np.log(count) / np.log(factor)


def test_growth_fits_large_chunks_exactly_or_geometrically(rng):
    cache = KVCache(*SHAPE, capacity=4, growth_factor=1.5)
    cache.append(*tokens(rng, 4))
    cache.append(*tokens(rng, 1))
    assert cache.capacity == 6
    cache.append(*tokens(rng, 95))
    assert cache.capacity == 100


def test_fixed_capacity_overflow_leaves_the_cache_unchanged(rng):
    cache = KVCache(*SHAPE, capacity=5)
    key, value = tokens(rng, 4)
    cache.append(key, value)
    with pytest.raises(ValueError, match="6 tokens exceed the fixed capacity 5"):
        cache.append(*tokens(rng, 2))
    assert (cache.length, cache.capacity) == (4, 5)
    np.testing.assert_array_equal(cache.keys, key)
    np.testing.assert_array_equal(cache.values, value)


def test_reserve_keeps_tokens_and_never_shrinks(rng):
    cache = KVCache(*SHAPE, capacity=3)
    key, value = tokens(rng, 3)
    mask = np.array([[True, False, True], [False, True, True]])
    cache.append(key, value, mask)
    cache.reserve(2)
    assert cache.capacity == 3
    cache.reserve(9)
    assert cache.capacity == 9
    for actual, expected in ((cache.keys, key), (cache.values, value), (cache.valid, mask)):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="capacity must be positive"):
        cache.reserve(0)


def test_truncate_and_reset_reuse_the_buffers(rng):
    cache = KVCache(*SHAPE, capacity=8, start_position=10)
    key, value = tokens(rng, 8)
    cache.append(key, value)
    np.testing.assert_array_equal(cache.positions, np.arange(10, 18))
    buffers = cache._keys, cache._values

    cache.truncate(3)
    assert (cache.length, cache.position, cache.capacity) == (3, 13, 8)
    new = tokens(rng, 2)
    cache.append(*new, np.array([[True, False], [True, True]]))
    np.testing.assert_array_equal(cache.keys, np.concatenate((key[:, :, :3], new[0]), axis=2))
    np.testing.assert_array_equal(cache.values, np.concatenate((value[:, :, :3], new[1]), axis=2))
    np.testing.assert_array_equal(cache.valid_lengths, [4, 5])

    cache.reset()
    assert (cache.length, cache.position, cache.start_position) == (0, 0, 0)
    assert cache.nbytes == 0 and cache.keys.shape == (2, 3, 0, 4)
    cache.append(*new)
    np.testing.assert_array_equal(cache.keys, new[0])
    np.testing.assert_array_equal(cache.valid, np.ones((2, 2), bool))  # no trace of the old mask
    cache.reset(5)
    assert cache.position == 5
    assert cache._keys is buffers[0] and cache._values is buffers[1]


def test_truncate_rejects_lengths_outside_of_the_cache(rng):
    cache = KVCache(*SHAPE, capacity=8)
    cache.append(*tokens(rng, 4))
    for length in (-1, 5):
        with pytest.raises(ValueError, match=r"\[0, 4\]"):
            cache.truncate(length)
    cache.truncate(4)
    assert cache.length == 4


def test_old_tokens_are_never_modified(rng):
    cache = KVCache(*SHAPE, capacity=2, growth_factor=2)
    history = []
    for _ in range(20):
        key, value = tokens(rng, 1)
        cache.append(key, value)
        history.append((key.copy(), value.copy()))
        key[...] = value[...] = np.nan  # the cache must hold copies
        for i, (k, v) in enumerate(history):
            np.testing.assert_array_equal(cache.keys[:, :, i : i + 1], k)
            np.testing.assert_array_equal(cache.values[:, :, i : i + 1], v)


def test_views_are_read_only(rng):
    cache = KVCache(*SHAPE, capacity=4)
    cache.append(*tokens(rng, 2))
    for view in (cache.keys, cache.values, cache.valid):
        with pytest.raises(ValueError, match="read-only"):
            view[...] = 0
    cache.append(*tokens(rng, 2))  # the buffers themselves stay writeable


@pytest.mark.parametrize(
    ("key_shape", "value_shape", "message"),
    [
        ((2, 3, 1, 5), (2, 3, 1, 5), "key must have shape"),
        ((2, 3, 1, 4), (2, 3, 1, 4), "value must have shape"),
        ((1, 3, 1, 4), (2, 3, 1, 5), "key must have shape"),
        ((2, 1, 1, 4), (2, 3, 1, 5), "key must have shape"),
        ((2, 3, 4), (2, 3, 1, 5), "key must have shape"),
        ((2, 3, 1, 4), (2, 3, 2, 5), "1 keys and 2 values"),
    ],
)
def test_wrong_shapes(key_shape, value_shape, message):
    cache = KVCache(*SHAPE, capacity=4)
    with pytest.raises(ValueError, match=message):
        cache.append(np.zeros(key_shape, np.float32), np.zeros(value_shape, np.float32))
    assert cache.length == 0


def test_wrong_dtypes_masks_and_values(rng):
    cache = KVCache(*SHAPE, capacity=4)
    key, value = tokens(rng, 2)
    with pytest.raises(TypeError, match="key has dtype float64, the cache float32"):
        cache.append(key.astype(np.float64), value)
    with pytest.raises(TypeError, match="value has dtype float16"):
        cache.append(key, value.astype(np.float16))
    with pytest.raises(TypeError, match="boolean"):
        cache.append(key, value, np.ones((2, 2)))
    for shape in ((2, 1), (2,), (1, 2), (2, 3)):
        with pytest.raises(ValueError, match=r"must have shape \(2, 2\)"):
            cache.append(key, value, np.ones(shape, bool))
    for bad in (np.nan, np.inf):
        for name, arrays in (("key", (key.copy(), value)), ("value", (key, value.copy()))):
            arrays[name == "value"][1, 2, 1, 3] = bad
            with pytest.raises(ValueError, match=f"{name} contains NaN"):
                cache.append(*arrays)
    assert cache.length == 0


def test_invalid_configuration():
    for i, name in enumerate(("batch_size", "num_kv_heads", "d_k", "d_v")):
        shape = list(SHAPE)
        shape[i] = 0
        with pytest.raises(ValueError, match=f"{name} must be positive"):
            KVCache(*shape, capacity=1)
    with pytest.raises(ValueError, match="capacity must be positive"):
        KVCache(*SHAPE, capacity=0)
    for factor in (1.0, 0.5, np.inf, np.nan):
        with pytest.raises(ValueError, match="growth_factor"):
            KVCache(*SHAPE, capacity=1, growth_factor=factor)
    with pytest.raises(ValueError, match="start_position"):
        KVCache(*SHAPE, capacity=1, start_position=-1)
    with pytest.raises(TypeError, match="float16, float32 or float64"):
        KVCache(*SHAPE, capacity=1, dtype=np.int64)
    with pytest.raises(TypeError):
        KVCache(*SHAPE, capacity=1.5)
