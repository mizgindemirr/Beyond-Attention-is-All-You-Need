"""Tests for the cost model, the measurement tools and the experiment definitions."""

import csv
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from attention import GroupedQueryAttention, sliding_window_mask
from attention.sliding_window import window_extent
from benchmarks.complexity import decoding_cost, layer_cost, window_pairs
from benchmarks.latency import LatencyStats, environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments import architecture_comparison as comparison
from experiments import head_analysis, sliding_window_analysis

RESULTS = Path(comparison.__file__).parent / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_cost_of_a_small_layer_by_hand():
    # d = 8, h = 2, g = 1, T = 3, B = 1: d_head = 4, W_K and W_V are 8 x 4.
    cost = layer_cost(8, 2, 1, 3)
    assert cost.parameters == 64 + 32 + 32 + 64
    assert cost.kv_bytes == 2 * 3 * 4 * 4
    assert cost.score_bytes == 2 * 3 * 3 * 4
    assert cost.projection_flops == 2 * 3 * (64 + 32 + 32 + 64)
    assert cost.attention_flops == 2 * (2 * 3 * 4 * 3) * 2  # two products per head
    assert cost.softmax_flops == 5 * 2 * 9
    assert cost.flops == 1152 + 288 + 90


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("g", [1, 2, 8])
def test_cost_model_matches_actual_tensors(dtype, g):
    cell = comparison.Cell(64, 8, g, 16, 2, dtype)
    cost = layer_cost(64, 8, g, 16, 2, dtype)
    layer, x = comparison.build_layer(cell), comparison.build_input(cell)
    assert layer.num_parameters == cost.parameters
    assert comparison.kv_tensor_bytes(layer, x) == cost.kv_bytes
    _, peak = measure_peak_memory(lambda: layer(x))
    assert peak >= cost.peak_bytes


def test_kv_heads_change_kv_memory_but_not_score_memory():
    costs = [layer_cost(512, 8, g, 256) for g in (8, 4, 2, 1)]
    assert [c.kv_bytes / costs[0].kv_bytes for c in costs] == [1, 0.5, 0.25, 0.125]
    assert len({c.score_bytes for c in costs}) == 1
    assert len({c.attention_flops for c in costs}) == 1


def test_decoding_cost_by_hand():
    # One token: projections 2 * (64 + 32 + 32 + 64), 2 heads x 5 keys x (4*4 + 5).
    cost = decoding_cost(8, 2, 1, 5)
    assert cost.cache_bytes == 2 * 5 * 4 * 4
    assert cost.flops == 2 * 192 + 2 * 5 * 21
    with pytest.raises(ValueError, match="invalid"):
        decoding_cost(8, 3, 1, 5)
    with pytest.raises(ValueError, match="invalid"):
        layer_cost(8, 2, 4, 5)


@pytest.mark.parametrize("length", [1, 5, 16])
@pytest.mark.parametrize(("window", "causal"), [(1, True), (4, True), (30, True), (4, False), (40, False)])
def test_window_pairs_match_the_mask(length, window, causal):
    expected = sliding_window_mask(length, window, causal=causal).sum()
    assert window_pairs(length, *window_extent(window, causal)) == expected


def test_latency_statistics():
    stats = LatencyStats.from_samples([1.0, 2.0, 3.0, 4.0, 10.0])
    assert (stats.mean, stats.median, stats.minimum, stats.repeats) == (4.0, 3.0, 1.0, 5)
    np.testing.assert_allclose(stats.std, np.sqrt(50 / 4))
    np.testing.assert_allclose(stats.p95, 8.8)  # linear interpolation: 4 + 0.8 * 6
    with pytest.raises(ValueError, match="two samples"):
        LatencyStats.from_samples([1.0])


def test_latency_measurement_interleaves_and_discards_warmup():
    calls = []
    stats = measure_latency(
        {"a": lambda: calls.append("a"), "b": lambda: calls.append("b")},
        warmup=2,
        repeats=3,
    )
    assert calls == ["a", "b"] * 5
    assert stats["a"].repeats == 3 and stats["a"].minimum >= 0


def test_peak_memory_of_known_allocations():
    def function():
        temporary = np.ones(1_000_000)
        return temporary[:10].copy()

    result, peak = measure_peak_memory(function)
    assert result.size == 10
    assert 8_000_000 <= peak < 8_050_000
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="already active"):
            measure_peak_memory(function)
    finally:
        tracemalloc.stop()


def test_environment_is_complete():
    assert all(isinstance(v, str) and v for v in environment().values())


def test_grid_definition():
    layouts, excluded = comparison.head_layouts()
    assert len(layouts) == 12
    assert [(r["num_heads"], r["num_kv_heads"]) for r in excluded] == [(4, 8), (4, 16), (8, 16)]
    kinds = {comparison.Cell(128, h, g, 64, 1, "float32").architecture for h, g in layouts}
    assert kinds == {"mha", "mqa", "gqa"}


def test_dtype_cells_share_the_problem():
    half, double = (
        comparison.Cell(64, 4, 2, 8, 1, dtype) for dtype in ("float16", "float64")
    )
    np.testing.assert_array_equal(comparison.build_input(half), comparison.build_input(double))
    a, b = comparison.build_layer(half), comparison.build_layer(double)
    assert isinstance(a, GroupedQueryAttention)
    np.testing.assert_array_equal(a.key.weight, b.key.weight)


def test_stored_grid_is_consistent_and_reproducible():
    rows = read("architecture_grid.csv")
    assert len(rows) == 4 * 12 * 6 * 3 * 3
    assert all(r["parameters"] == r["measured_parameters"] for r in rows)
    assert all(r["theory_kv_bytes"] == r["measured_kv_bytes"] for r in rows)
    for r in rows:
        cost = layer_cost(
            *(int(r[k]) for k in ("d_model", "num_heads", "num_kv_heads", "length", "batch")),
            r["dtype"],
        )
        assert int(r["theory_peak_bytes"]) == cost.peak_bytes
        assert int(r["theory_flops"]) == cost.flops
        assert int(r["measured_peak_bytes"]) >= cost.peak_bytes  # it is a lower bound
    cells = tuple(comparison.Cell(128, 4, 2, 64, 4, d) for d in comparison.DTYPES)
    stored = [
        r
        for r in rows
        if (r["d_model"], r["num_heads"], r["num_kv_heads"]) == ("128", "4", "2")
        and (r["length"], r["batch"]) == ("64", "4")
    ]
    for actual, expected in zip(comparison.evaluate_cells(cells), stored, strict=True):
        assert str(actual["theory_flops"]) == expected["theory_flops"]
        # Rounding errors depend on the BLAS kernel, their magnitude does not.
        ratio = actual["max_abs_error"] / float(expected["max_abs_error"])
        assert 1 / 4 < ratio < 4


def test_exponent_fit():
    assert sliding_window_analysis.exponent([1, 2, 4], [3, 12, 48]) == pytest.approx(2)


def test_stored_head_statistics_are_reproducible():
    stored = read("head_analysis_synthetic.csv")
    for actual, expected in zip(head_analysis.synthetic_rows(), stored, strict=True):
        assert actual["pattern"] == expected["pattern"]
        for metric in ("entropy", "effective_heads", "effective_rank", "stable_rank"):
            assert actual[metric] == pytest.approx(float(expected[metric]), abs=1e-9)
    random = read("head_analysis_random.csv")
    assert {r["mask"] for r in random} == {"none", "causal", "causal_padded", "sliding_window"}
