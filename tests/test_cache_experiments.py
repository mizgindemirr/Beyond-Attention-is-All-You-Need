"""Checks of the cost formulas for decoding and of the experiments with small problems."""

import numpy as np
import pytest

from attention import CachedAttention, KVCache, SlidingKVCache
from benchmarks.complexity import (
    decoding_cost,
    kv_cache_bytes,
    layer_cost,
    uncached_step_flops,
)
from benchmarks.memory import process_peak_memory
from experiments import (
    cache_allocation,
    cache_benchmark,
    cache_precision,
    decoding_scaling,
    sliding_cache_analysis,
)
from experiments.recomputation_analysis import saturation_rows


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("groups", [1, 2, 8])
def test_cache_formula_equals_the_tensor_sizes(rng, groups, dtype):
    batch, length, capacity, d_k, d_v = 3, 7, 10, 4, 6
    cache = KVCache(batch, groups, d_k, d_v, capacity=capacity, dtype=dtype)
    cache.append(
        rng.normal(size=(batch, groups, length, d_k)).astype(dtype),
        rng.normal(size=(batch, groups, length, d_v)).astype(dtype),
    )
    options = {"batch": batch, "dtype": dtype}
    assert cache.nbytes == kv_cache_bytes(length, groups, d_k, d_v, **options)
    assert cache.allocated_nbytes == kv_cache_bytes(capacity, groups, d_k, d_v, **options)
    ring = SlidingKVCache(batch, groups, d_k, d_v, window_size=5, dtype=dtype)
    assert ring.allocated_nbytes == kv_cache_bytes(5, groups, d_k, d_v, **options)


def test_cache_formula_by_hand():
    # 32 layers, 8 of 32 heads, 128 dimensions per head, 8192 tokens, two bytes: 1 GiB
    assert kv_cache_bytes(8192, 8, 128, 128, dtype="float16", layers=32) == 2**30
    assert kv_cache_bytes(1, 1, 1, 1) == 8
    assert decoding_cost(512, 8, 2, 100).cache_bytes == kv_cache_bytes(100, 2, 64, 64)


def test_uncached_operations_by_hand():
    d, h, g, t = 8, 2, 1, 5
    # W_Q and W_O have 64 entries, W_K and W_V 32 each.
    cached = 2 * (2 * 64 + 2 * 32) + (4 * 4 + 5) * h * t
    assert decoding_cost(d, h, g, t).flops == cached
    assert uncached_step_flops(d, h, g, t, last_query_only=True) == cached + 4 * 2 * (32 + 32)
    assert uncached_step_flops(d, h, g, t) == layer_cost(d, h, g, t).flops
    assert uncached_step_flops(d, h, g, 1) == decoding_cost(d, h, g, 1).flops


def test_fill_cache_equals_prefill():
    layer = cache_benchmark.make_layer(16, 4, 2)
    cached = CachedAttention(layer)
    x = cache_benchmark.tokens(9, 16)
    filled, expected = (cached.new_cache(1, capacity=9) for _ in range(2))
    cache_benchmark.fill_cache(cached, x, filled)
    cached.prefill(x, expected)
    np.testing.assert_array_equal(filled.keys, expected.keys)
    np.testing.assert_array_equal(filled.values, expected.values)


def test_decoding_comparison():
    rows = cache_benchmark.compare_methods(16, 16, warmup=0, repeats=2)
    assert [r["method"] for r in rows] == ["full prefix", "last query", "cached", "cached, m=8"]
    for row in rows:
        assert row["max_absolute_difference"] < 5e-6
        assert row["normalized_error_float64"] < 1e-6
        assert row["step_median_s"] <= row["step_p95_s"]
    operations = [r["theory_decode_operations"] for r in rows]
    assert operations[0] > operations[1] > operations[2]
    # Chunks score up to seven masked keys per query in addition.
    assert operations[2] < operations[3] < 1.1 * operations[2]
    assert [r["cache_logical_bytes"] for r in rows] == [0, 0, *[32 * 2 * 256 * 4] * 2]


def test_architecture_comparison(monkeypatch):
    monkeypatch.setattr(cache_benchmark, "KV_HEADS", (16, 4, 1))
    rows = cache_benchmark.compare_architectures(8, repeats=2)
    for row in rows:
        assert row["measured_logical_bytes"] == row["theory_logical_bytes"]
        assert row["measured_allocated_bytes"] == row["theory_allocated_bytes"]
    sizes = [r["measured_logical_bytes"] for r in rows]
    assert sizes == [16 * sizes[2], 4 * sizes[2], sizes[2]]


def test_kernel_and_warmth_measurements(monkeypatch):
    monkeypatch.setattr(cache_benchmark, "EVICTION_BYTES", 2**16)
    rows = cache_benchmark.compare_kernels(16, repeats=2)
    assert [r["queries"] for r in rows] == list(cache_benchmark.QUERIES)
    assert cache_benchmark.compare_warmth(16, repeats=2)["cache_logical_bytes"] == 16 * 2 * 256 * 4


def test_scaling_excludes_only_the_dense_matrix():
    budget = decoding_scaling.dense_bytes(64)
    rows, excluded = decoding_scaling.run((32, 64, 128), budget)
    assert [(r["method"], r["context"]) for r in excluded] == [("full prefix", 128)]
    dense = [r["context"] for r in rows if r["method"] == "full prefix"]
    assert dense == [32, 64] and len(rows) == 14
    assert max(r["max_absolute_difference"] for r in rows) < 5e-6
    fits = {r["method"]: r for r in decoding_scaling.exponents(rows, start=32)}
    assert fits["cached"]["points"] == 3
    assert 0 < fits["cached"]["exponent_theory_operations"] < 1  # the projections are constant


def test_operations_scale_linearly_with_and_quadratically_without_a_cache():
    def growth(name):
        small, large = (decoding_scaling.operations(name, n) for n in (2**20, 2**21))
        return large / small

    assert growth("cached") == pytest.approx(2, abs=0.02)
    assert growth("last query") == pytest.approx(2, abs=0.02)
    assert growth("full prefix") == pytest.approx(4, abs=0.02)
    # Causal blocks visit the fraction (1 + b / L) / 2 of all pairs; projections stay the same.
    length, block = 2**14, decoding_scaling.BLOCK
    heads = decoding_scaling.HEADS
    cost = layer_cost(decoding_scaling.D_MODEL, heads, heads, length)
    visited = (cost.attention_flops + cost.softmax_flops) * (1 + block / length) / 2
    expected = cost.projection_flops + visited
    assert decoding_scaling.operations("full prefix, blockwise", length) == pytest.approx(expected)


def test_window_measurements():
    row = sliding_cache_analysis.measure_window(8, 30, repeats=5)
    assert row["cache_allocated_bytes"] == row["cache_logical_bytes"] == row["theory_bytes"]
    assert max(row["max_difference_single"], row["max_difference_chunked"]) < 5e-6
    rows = sliding_cache_analysis.long_sequences(8, (8, 64, 512), repeats=2)
    ring = [r["cache_allocated_bytes"] for r in rows if r["cache"] == "ring"]
    full = [r["cache_logical_bytes"] for r in rows if r["cache"] == "full"]
    assert ring == [ring[0]] * 3
    assert full == [ring[0], 8 * ring[0], 64 * ring[0]]


def test_precision_measurements():
    rows = {
        (r["layer_dtype"], r["cache_dtype"]): r
        for r in cache_precision.storage_rows(32, replicates=2, repeats=2)
    }
    error = {k: r["relative_error_mean"] for k, r in rows.items()}
    assert error["float64", "float64"] == 0
    assert error["float64", "float32"] < 1e-6 < 1e-4 < error["float32", "float16"] < 1e-2
    # Storage dominates: a more precise layer does not repair a float16 cache.
    assert error["float64", "float16"] == pytest.approx(error["float32", "float16"], rel=0.05)
    double, single, half = (
        rows["float64", storage]["cache_logical_bytes"]
        for storage in ("float64", "float32", "float16")
    )
    assert double == 2 * single == 4 * half


def test_float16_accumulation_saturates():
    rows = {
        (r["scores"], r["accumulation_dtype"]): r
        for r in cache_precision.accumulation_rows((4096,))
    }
    assert rows["flat", "float16"]["normaliser"] == 2048
    assert rows["flat", "float16"]["exact_normaliser"] == 4096
    assert rows["flat", "float32"]["normaliser"] == 4096
    for scores in ("flat", "random"):
        assert rows[scores, "float16"]["relative_error"] > 0.01
        assert rows[scores, "float32, rounded (package)"]["relative_error"] < 1e-3


def test_allocation_strategies(monkeypatch):
    monkeypatch.setattr(cache_allocation, "isolated", lambda function, *arguments: 0)
    rows = {r["strategy"]: r for r in cache_allocation.run((300,), repeats=2, warmup=0)}
    token = 8 * 64 * 4
    assert rows["concatenate"]["copied_tokens"] == 300 * 299 // 2
    assert rows["preallocated"]["reallocations"] == rows["ring"]["reallocations"] == 0
    assert rows["growth 2"]["copied_tokens"] == 16 + 32 + 64 + 128 + 256
    assert rows["growth 2"]["allocated_bytes"] == 512 * token
    assert rows["ring"]["logical_bytes"] == 256 * token
    for name in ("concatenate", "preallocated", "growth 1.5", "growth 2"):
        assert rows[name]["logical_bytes"] == 300 * token
        assert rows[name]["peak_bytes"] >= rows[name]["allocated_bytes"]
    # Old and new arrays coexist, one of keys and values at a time.
    assert rows["concatenate"]["peak_bytes"] == pytest.approx(1.5 * 300 * token, rel=0.02)


def test_process_peak_memory_never_decreases():
    before = process_peak_memory()
    array = np.ones(2**24)
    during = process_peak_memory()
    del array
    assert 2**20 < before <= during <= process_peak_memory()


def test_shifted_values_remove_the_error_of_saturated_queries():
    rows = [r for r in saturation_rows(64, (30.0, 100.0)) if r["remainder_up_to"] <= 1e-6]
    assert rows
    for row in rows:
        assert row["blockwise_float64_median_error"] > 1e-10
        assert row["shifted_float64_median_error"] < 1e-14
        assert row["shifted_float32_median_error"] < 1e-3
