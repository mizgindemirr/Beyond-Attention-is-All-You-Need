import tracemalloc

import numpy as np
import pytest

from attention import (
    BlockwiseAttention,
    CachedAttention,
    CrossAttention,
    GroupedQueryAttention,
    KVCache,
    MultiHeadAttention,
    MultiQueryAttention,
    SelfAttention,
    SlidingKVCache,
    SlidingWindowAttention,
    padding_mask,
)

DTYPES = (np.float16, np.float32, np.float64)
WIDTH, LENGTH = 12, 30
CHUNKS = {
    "prefill": [30],
    "token by token": [1] * 30,
    "equal chunks": [7, 7, 7, 7, 2],
    "irregular chunks": [2, 11, 1, 1, 9, 6],
    "prefill and decode": [18] + [1] * 12,
}


def make_layer(name, dtype=np.float64, causal=True):
    rng = np.random.default_rng(1)
    options = {"causal": causal, "bias": True, "dtype": dtype}
    if name.startswith("blockwise "):
        return BlockwiseAttention(make_layer(name[10:], dtype, causal), 4, 5)
    return {
        "single-head": lambda: SelfAttention.initialize(WIDTH, 5, 4, rng, **options),
        "multi-head": lambda: MultiHeadAttention.initialize(WIDTH, 4, rng, d_v=5, **options),
        "grouped-query": lambda: GroupedQueryAttention.initialize(
            WIDTH, 6, 2, rng, d_k=3, d_v=4, **options
        ),
        "multi-query": lambda: MultiQueryAttention.initialize(WIDTH, 4, rng, d_k=5, **options),
    }[name]()


BASE = ("single-head", "multi-head", "grouped-query", "multi-query")
LAYERS = (*BASE, *(f"blockwise {name}" for name in BASE))


def run_chunks(cached, x, chunks, cache, mask=None, **options):
    """Evaluate ``x`` in chunks; the first one with ``prefill`` if the cache is empty."""
    results, start = [], 0
    for size in chunks:
        part = slice(start, start + size)
        call = cached.decode if cache.length else cached.prefill
        padding = None if mask is None else mask[:, part]
        results.append(call(x[:, part], cache, key_padding_mask=padding, **options))
        start += size
    return results


def assert_equivalent(actual, reference, factor=16):
    """Allow ``factor`` rounding errors of the largest value.

    Dense and incremental evaluation use matrix products of different shapes, for which BLAS
    sums the same terms in another order. Bitwise equality can therefore not be expected.
    """
    assert actual.dtype == reference.dtype and actual.shape == reference.shape
    bound = factor * np.finfo(reference.dtype).eps * np.abs(reference).max(initial=1.0)
    assert np.abs(actual - reference).max(initial=0.0) <= bound


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS)
@pytest.mark.parametrize("name", LAYERS)
def test_cached_attention_equals_full_causal_attention(rng, name, chunks, dtype):
    layer = make_layer(name, dtype)
    x = rng.normal(size=(3, LENGTH, WIDTH)).astype(dtype)
    valid = rng.random((3, LENGTH)) < 0.8
    valid[0, :4] = False  # queries without any admissible key
    options = {"return_weights": True} if name.startswith("blockwise") else {}
    expected = layer(x, key_padding_mask=valid, **options)
    cached = CachedAttention(layer)
    cache = cached.new_cache(3, capacity=1, growth_factor=2, start_position=1000)
    start = 0
    for result in run_chunks(cached, x, chunks, cache, valid, return_weights=True):
        stop = start + result.output.shape[1]
        assert_equivalent(result.output, expected.output[:, start:stop])
        assert_equivalent(result.weights, expected.weights[..., start:stop, :stop])
        assert not expected.weights[..., start:stop, stop:].any()  # nothing was cut off
        start = stop
    assert start == cache.length == LENGTH and cache.position == 1000 + LENGTH


@pytest.mark.parametrize("name", LAYERS)
def test_no_mask_and_no_weights_by_default(rng, name):
    layer = make_layer(name)
    x = rng.normal(size=(2, LENGTH, WIDTH))
    cached = CachedAttention(layer)
    cache = cached.new_cache(2, capacity=LENGTH)
    results = run_chunks(cached, x, [10, 1, 1, 18], cache)
    assert all(r.weights is None for r in results)
    assert_equivalent(np.concatenate([r.output for r in results], axis=1), layer(x).output)


@pytest.mark.parametrize("tokens", [1, 3])
def test_window_returns_weights_on_request_only(rng, tokens):
    layer = MultiHeadAttention.initialize(WIDTH, 4, rng, causal=True, dtype=np.float64)
    cached = CachedAttention(SlidingWindowAttention(layer, 5))
    x = rng.normal(size=(1, tokens, WIDTH))
    assert cached.decode(x, cached.new_cache(1)).weights is None
    weights = cached.decode(x, cached.new_cache(1), return_weights=True).weights
    assert weights.shape == (1, 4, tokens, 5)


@pytest.mark.parametrize("name", BASE)
def test_cache_holds_the_projections_of_the_layer(rng, name):
    layer = make_layer(name)
    x = rng.normal(size=(2, LENGTH, WIDTH))
    cached = CachedAttention(layer)
    cache = cached.new_cache(2, capacity=LENGTH)
    run_chunks(cached, x, [1] * LENGTH, cache)
    _, key, value = layer._project(x, None)
    heads = {"single-head": 1, "multi-head": 4, "grouped-query": 2, "multi-query": 1}[name]
    assert cache.num_kv_heads == heads  # never the number of query heads
    assert_equivalent(cache.keys, key.reshape(cache.keys.shape))
    assert_equivalent(cache.values, value.reshape(cache.values.shape))


def test_decoding_projects_only_new_tokens(rng, monkeypatch):
    from attention import projections

    lengths = []
    original = projections.LinearProjection.__call__

    def recorded(self, x):
        lengths.append(x.shape[-2])
        return original(self, x)

    monkeypatch.setattr(projections.LinearProjection, "__call__", recorded)
    cached = CachedAttention(make_layer("grouped-query"))
    cache = cached.new_cache(1, capacity=40)
    x = rng.normal(size=(1, 40, WIDTH))
    cached.prefill(x[:, :30], cache)
    lengths.clear()
    cached.decode(x[:, 30:31], cache)
    cached.decode(x[:, 31:35], cache)
    assert lengths == [1] * 4 + [4] * 4  # W_Q, W_K, W_V and W_O


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("name", LAYERS)
def test_padded_sequences_equal_unpadded_ones(rng, name, side):
    """Prompts of different lengths decode as if each of them were alone in the cache."""
    layer = make_layer(name)
    cached = CachedAttention(layer)
    prompts, new = np.array([9, 4, 1]), 6
    valid = padding_mask(prompts)
    if side == "left":
        valid = valid[:, ::-1]
    x = rng.normal(size=(3, 9 + new, WIDTH))
    cache = cached.new_cache(3, capacity=20)
    prefill = cached.prefill(x[:, :9], cache, key_padding_mask=valid).output
    steps = [cached.decode(x[:, [9 + i]], cache).output for i in range(new)]
    np.testing.assert_array_equal(cache.valid_lengths, prompts + new)
    for i in range(3):
        real = np.concatenate((x[i, :9][valid[i]], x[i, 9:]))[np.newaxis]
        expected = layer(real).output[0]
        assert_equivalent(prefill[i][valid[i]], expected[: prompts[i]])
        assert_equivalent(np.concatenate(steps, axis=1)[i], expected[prompts[i] :])


def test_sequences_of_a_batch_are_independent(rng):
    cached = CachedAttention(make_layer("multi-head"))
    x = rng.normal(size=(4, 12, WIDTH))
    together = run_chunks(cached, x, [5, 1, 6], cached.new_cache(4, capacity=12))
    for i in range(4):
        alone = run_chunks(cached, x[[i]], [5, 1, 6], cached.new_cache(1, capacity=12))
        for a, b in zip(together, alone):
            assert_equivalent(a.output[[i]], b.output)


@pytest.mark.parametrize("name", LAYERS)
def test_queries_without_keys_have_zero_attention(rng, name):
    layer = make_layer(name)
    cached = CachedAttention(layer)
    cache = cached.new_cache(1, capacity=4)
    mask = np.zeros((1, 1), bool)
    empty = cached.decode(rng.normal(size=(1, 1, WIDTH)), cache, key_padding_mask=mask,
                          return_weights=True)
    base = cached.layer
    bias = 0.0 if name.endswith("single-head") else (
        base.output_projection if hasattr(base, "output_projection") else base.output
    ).bias
    np.testing.assert_array_equal(empty.output[0, 0], np.broadcast_to(bias, empty.output.shape[2:]))
    assert not empty.weights.any()
    # The padding stays excluded: the next token attends to itself only.
    result = cached.decode(rng.normal(size=(1, 1, WIDTH)), cache, return_weights=True)
    np.testing.assert_array_equal(result.weights.reshape(-1, 2)[0], [0.0, 1.0])


def test_later_tokens_do_not_change_earlier_outputs(rng):
    cached = CachedAttention(make_layer("grouped-query"))
    x = rng.normal(size=(1, 20, WIDTH))
    y = x.copy()
    y[:, 14:] = 100.0
    a, b = (
        run_chunks(cached, z, [10, 10], cached.new_cache(1, capacity=20))[1].output for z in (x, y)
    )
    np.testing.assert_allclose(a[:, :4], b[:, :4], rtol=1e-12)
    assert (np.abs(a[:, 4:] - b[:, 4:]).max(axis=-1) > 1e-3).all()


def test_truncated_and_reused_cache(rng):
    layer = make_layer("multi-query")
    cached = CachedAttention(layer)
    x, y = rng.normal(size=(2, 1, 16, WIDTH))
    cache = cached.new_cache(1, capacity=16)
    run_chunks(cached, x, [16], cache)
    cache.truncate(6)
    branch = np.concatenate((x[:, :6], y[:, 6:12]), axis=1)
    assert_equivalent(cached.decode(y[:, 6:12], cache).output, layer(branch).output[:, 6:])
    cache.reset(50)
    assert_equivalent(cached.prefill(y, cache).output, layer(y).output)
    assert cache.position == 66


@pytest.mark.parametrize("dtype", DTYPES)
def test_repeated_runs_are_bitwise_equal(rng, dtype):
    cached = CachedAttention(make_layer("grouped-query", dtype))
    x = rng.normal(size=(2, LENGTH, WIDTH)).astype(dtype)
    first, second = (
        run_chunks(cached, x, [11] + [1] * 19, cached.new_cache(2, capacity=LENGTH + extra))
        for extra in (0, 37)
    )
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.output, b.output)


# Precision


@pytest.mark.parametrize("name", LAYERS)
def test_storage_dtype_can_differ_from_the_layer(rng, name):
    layer = make_layer(name, np.float32)
    cached = CachedAttention(layer)
    x = rng.normal(size=(2, LENGTH, WIDTH)).astype(np.float32)
    half = cached.new_cache(2, capacity=LENGTH, dtype=np.float16)
    single = cached.new_cache(2, capacity=LENGTH)
    outputs = [
        np.concatenate([r.output for r in run_chunks(cached, x, [20] + [1] * 10, c)], axis=1)
        for c in (half, single)
    ]
    assert half.dtype == np.float16 and 2 * half.nbytes == single.nbytes
    np.testing.assert_array_equal(half.keys, single.keys.astype(np.float16))
    assert outputs[0].dtype == np.float32
    error = np.abs(outputs[0] - outputs[1]).max()
    # Errors of single precision would be 1e-7; those of rounded keys and values exceed that.
    assert 1e-5 < error < 10 * np.finfo(np.float16).eps


def test_values_that_do_not_fit_into_the_cache_dtype(rng):
    cached = CachedAttention(make_layer("multi-head", np.float32))
    cache = cached.new_cache(1, capacity=4, dtype=np.float16)
    cached.prefill(np.ones((1, 2, WIDTH), np.float32), cache)
    with pytest.raises(FloatingPointError, match="cached key overflowed the range of float16"):
        cached.decode(np.full((1, 1, WIDTH), 1e6, np.float32), cache)
    assert cache.length == 2


# Invalid states and arguments


def test_only_causal_self_attention_is_accepted(rng):
    for name in LAYERS:
        with pytest.raises(ValueError, match="requires causal attention"):
            CachedAttention(make_layer(name, causal=False))
    with pytest.raises(ValueError, match="requires causal attention"):
        CachedAttention(
            SlidingWindowAttention(make_layer("multi-head", causal=False), window_size=4)
        )
    cross = CrossAttention.initialize(8, 8, 4, 4, rng)
    for layer in (cross, BlockwiseAttention(cross), object()):
        with pytest.raises(TypeError, match="cannot be evaluated with a cache"):
            CachedAttention(layer)
    with pytest.raises(ValueError, match="equal query and source dimensions"):
        CachedAttention(MultiHeadAttention.initialize(8, 2, rng, d_source=6, causal=True))


def test_prefill_requires_an_empty_cache(rng):
    cached = CachedAttention(make_layer("multi-head"))
    cache = cached.new_cache(1, capacity=8)
    x = rng.normal(size=(1, 4, WIDTH))
    cached.prefill(x, cache)
    with pytest.raises(ValueError, match="prefill requires an empty cache, got 4 tokens"):
        cached.prefill(x, cache)
    assert cache.length == 4


def test_cache_must_match_the_layer(rng):
    x = rng.normal(size=(1, 1, WIDTH))
    layer = make_layer("multi-head")  # g=4, d_k=3, d_v=5
    cached = CachedAttention(layer)
    for shape in ((1, 2, 3, 5), (1, 4, 4, 5), (1, 4, 3, 3)):
        with pytest.raises(ValueError, match="the layer"):
            cached.decode(x, KVCache(*shape, capacity=4, dtype=np.float64))
    with pytest.raises(TypeError, match="expected a KVCache, got SlidingKVCache"):
        cached.decode(x, SlidingKVCache(1, 4, 3, 5, window_size=4, dtype=np.float64))
    windowed = CachedAttention(SlidingWindowAttention(layer, 4))
    with pytest.raises(TypeError, match="expected a SlidingKVCache, got KVCache"):
        windowed.decode(x, cached.new_cache(1, capacity=4))
    with pytest.raises(ValueError, match="window_size=5, the layer 4"):
        windowed.decode(x, SlidingKVCache(1, 4, 3, 5, window_size=5, dtype=np.float64))
    with pytest.raises(ValueError, match="capacity is required"):
        cached.new_cache(1)
    for options in ({"capacity": 4}, {"growth_factor": 2.0}):
        with pytest.raises(ValueError, match="is its window size"):
            windowed.new_cache(1, **options)


@pytest.mark.parametrize("name", ["multi-head", "blockwise multi-head", "window"])
def test_invalid_inputs_leave_the_cache_unchanged(rng, name):
    layer = (
        SlidingWindowAttention(make_layer("multi-head"), 6)
        if name == "window"
        else make_layer(name)
    )
    cached = CachedAttention(layer)
    cache = cached.new_cache(2, **({} if name == "window" else {"capacity": 5}))
    x = rng.normal(size=(2, 4, WIDTH))
    cached.prefill(x, cache)
    token = x[:, :1]
    nan = token.copy()
    nan[1, 0, 3] = np.nan
    cases = [
        (nan, {}, ValueError),
        (token.astype(np.float32), {}, TypeError),
        (token.astype(int), {}, TypeError),
        (token[:1], {}, ValueError),
        (token[:, :0], {}, ValueError),
        (token[0], {}, ValueError),
        (token[..., :-1], {}, ValueError),
        (token, {"key_padding_mask": np.ones((2, 1))}, TypeError),
        (token, {"key_padding_mask": np.ones((2, 2), bool)}, ValueError),
        (x[:, :2], {"key_padding_mask": np.ones((2, 2))}, TypeError),
        (x[:, :2], {"key_padding_mask": np.ones((1, 2), bool)}, ValueError),
        (np.full((2, 1, WIDTH), 1e200), {}, FloatingPointError),
        (np.full((2, 3, WIDTH), 1e200), {}, (FloatingPointError, ValueError)),
    ]
    if name != "window":
        cases.append((x[:, :2], {}, ValueError))  # exceeds the capacity
    for bad, options, error in cases:
        with pytest.raises(error):
            cached.decode(bad, cache, **options)
        assert (cache.length, cache.position) == (4, 4)
    y = np.concatenate((x, token), axis=1)
    assert_equivalent(cached.decode(token, cache).output, layer(y).output[:, 4:])


# Memory


def test_blockwise_prefill_avoids_the_score_matrix(rng):
    length = 2048
    x = rng.normal(size=(1, length, 16)).astype(np.float32)
    layer = MultiHeadAttention.initialize(16, 2, rng, causal=True)
    peaks = []
    for evaluated in (BlockwiseAttention(layer, 64, 64), layer):
        cached = CachedAttention(evaluated)
        cache = cached.new_cache(1, capacity=length)
        tracemalloc.start()
        try:
            cached.prefill(x, cache)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert peaks[0] < length**2 / 4 < 8 * length**2 < peaks[1]


@pytest.mark.parametrize("name", ["multi-query", "grouped-query", "multi-head"])
def test_shared_heads_are_not_replicated(rng, name):
    heads, width, length = 8, 32, 2000
    groups = {"multi-query": 1, "grouped-query": 2, "multi-head": 8}[name]
    layer = GroupedQueryAttention.initialize(64, heads, groups, rng, d_k=width, causal=True)
    cached = CachedAttention(layer)
    cache = cached.new_cache(1, capacity=length)
    x = rng.normal(size=(1, length, 64)).astype(np.float32)
    CachedAttention(BlockwiseAttention(layer)).prefill(x[:, :-1], cache)
    assert cache.allocated_nbytes == groups * length * (width + 8) * 4
    tracemalloc.start()
    try:
        cached.decode(x[:, -1:], cache)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    scores = heads * length * 4
    assert peak < 2 * scores + 20_000  # no term for keys or values, neither copied nor repeated
