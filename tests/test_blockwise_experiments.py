import numpy as np
import pytest

from attention.backward import (
    blockwise_attention_backward,
    blockwise_attention_forward,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from benchmarks.complexity import attention_cost
from benchmarks.memory import measure_memory
from experiments import (
    block_size_analysis,
    blockwise_learning,
    blockwise_memory_scaling,
    blockwise_validation,
    online_softmax_analysis,
    recomputation_analysis,
)
from experiments.learning_experiment import BLOCKWISE, train


def count_by_hand(length, source_length, d_k, d_v, blocks, causal):
    """Count forward operations by walking over all blocks and all queries."""
    total = 0
    for start in range(0, length, blocks[0]):
        rows = range(start, min(start + blocks[0], length))
        keys = min(rows.stop, source_length) if causal else source_length
        for first in range(0, keys, blocks[1]):
            columns = min(first + blocks[1], keys) - first
            total += len(rows) * columns * (2 * d_k + 2 * d_v + 5)
            total += len(rows) * (2 * d_v + 7)
    return total


@pytest.mark.parametrize("blocks", [(1, 1), (4, 3), (16, 7), (64, 64)])
@pytest.mark.parametrize("causal", [False, True])
def test_operation_count(blocks, causal):
    s = 21 if causal else 34
    cost = attention_cost(21, s, 8, 4, blocks=blocks, causal=causal, num_heads=3, batch=2)
    assert cost.forward_operations == 6 * count_by_hand(21, s, 8, 4, blocks, causal)


def test_operations_stay_quadratic_and_memory_becomes_linear():
    small, large = (attention_cost(n, n, 64, 64, blocks=(128, 128)) for n in (8192, 16384))
    assert large.forward_operations / small.forward_operations == pytest.approx(4, rel=1e-3)
    assert large.backward_operations / small.backward_operations == pytest.approx(4, rel=1e-3)
    assert large.total_peak_bytes <= 2 * small.total_peak_bytes
    dense = attention_cost(16384, 16384, 64, 64)
    assert dense.forward_operations < large.forward_operations
    assert dense.score_bytes == 4 * 16384**2
    causal = attention_cost(16384, 16384, 64, 64, blocks=(128, 128), causal=True)
    assert causal.forward_operations / large.forward_operations == pytest.approx(0.5, rel=0.01)


@pytest.mark.parametrize("blocks", [None, (128, 128), (64, 256), (1024, 1024)])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_theoretical_memory_matches_the_measurement(blocks, kv_heads, rng):
    length, width, heads = 1024, 32, 4
    q = rng.normal(size=(kv_heads, heads // kv_heads, length, width)).astype(np.float32)
    k, v = rng.normal(size=(2, kv_heads, 1, length, width)).astype(np.float32)
    if blocks is None:
        (result, context), forward = measure_memory(
            lambda: scaled_dot_product_attention_forward(q, k, v)
        )
        backward_pass = scaled_dot_product_attention_backward
    else:
        (result, context), forward = measure_memory(
            lambda: blockwise_attention_forward(
                q, k, v, query_block_size=blocks[0], key_block_size=blocks[1]
            )
        )
        backward_pass = blockwise_attention_backward
    _, backward = measure_memory(lambda: backward_pass(context, result.output))
    cost = attention_cost(
        length, length, width, width, num_heads=heads, num_kv_heads=kv_heads, blocks=blocks
    )
    assert context.nbytes == cost.saved_bytes
    # NumPy allocates iteration buffers of constant size for in-place operations that broadcast.
    buffers = 110_000
    for use, expected in (
        (forward, cost.forward_peak_bytes),
        (backward, cost.backward_peak_bytes),
    ):
        assert 0.98 * expected <= use.peak <= 1.01 * expected + buffers


def test_finiteness_checks_dominate_for_many_keys(rng):
    # One boolean per element of the largest operand, more than two small blocks need.
    q = rng.normal(size=(4, 32)).astype(np.float32)
    k, v = rng.normal(size=(2, 100_000, 32)).astype(np.float32)
    _, use = measure_memory(
        lambda: blockwise_attention_forward(q, k, v, query_block_size=4, key_block_size=16)
    )
    cost = attention_cost(4, 100_000, 32, 32, blocks=(4, 16))
    assert cost.forward_auxiliary_bytes == k.size
    assert use.peak == pytest.approx(k.size, rel=0.01)


def test_invalid_cost_arguments():
    with pytest.raises(ValueError, match="float16"):
        attention_cost(4, 4, 2, 2, dtype="float16")
    with pytest.raises(ValueError, match="equal lengths"):
        attention_cost(4, 5, 2, 2, blocks=(2, 2), causal=True)


def test_measure_memory_separates_peak_and_retained():
    def function():
        np.ones(1 << 20)
        return np.ones(1 << 17)

    _, use = measure_memory(function)
    assert use.peak == pytest.approx(8 << 20, rel=0.01)
    assert use.retained == pytest.approx(8 << 17, rel=0.01)


def test_online_softmax_analysis():
    rows = online_softmax_analysis.run((64,))
    assert len(rows) == 3 * 3 * 3 * 3
    assert all(r["state_bytes"] <= 2 * 8 * 8 for r in rows)
    for row in rows:
        eps = np.finfo(np.float64 if row["dtype"] == "float64" else np.float32).eps
        assert row["log_sum_exp_max_relative"] < 64 * eps
    by_order = {r["order"]: r["rescaled_fraction"] for r in rows if r["block_size"] == 1}
    assert by_order["increasing"] > by_order["random"] > by_order["decreasing"]


def test_memory_scaling_and_budget():
    rows, excluded = blockwise_memory_scaling.run((128, 256), (64,), budget=1_200_000)
    assert {r["implementation"] for r in excluded} == {"dense"}
    assert {r["length"] for r in excluded} == {256}
    assert {r["length"] for r in rows if r["implementation"] == "blockwise"} == {128, 256}
    for row in rows:
        assert row["saved_bytes"] == row["theory_saved_bytes"]
        if row["length"] == 128:
            assert row["output_normalized_error"] < 1e-6
            assert row["gradient_normalized_error"] < 1e-6


def test_pareto_frontier():
    points = [(1, 9), (2, 5), (3, 5), (4, 1), (5, 2)]
    rows = [{"step_median_s": a, "step_peak_bytes": b} for a, b in points]
    block_size_analysis.mark_pareto(rows)
    assert [r["pareto"] for r in rows] == [True, True, False, True, False]


def test_block_size_analysis():
    rows = block_size_analysis.run(((64, 8, (16, 40)),), repeats=2)
    assert len(rows) == 5 and any(r["pareto"] for r in rows)
    assert all(r["gradient_normalized_error"] < 1e-6 for r in rows)


def test_recomputation_strategies():
    rows = {r["strategy"]: r for r in recomputation_analysis.measure(256, causal=True)}
    assert rows["recompute"]["saved_ratio"] < 1
    assert rows["blockwise"]["context_difference"] < 1e-6
    assert rows["sliding window"]["context_difference"] > 0.1


def test_saturation_limits_the_relative_accuracy_of_recomputation():
    rows = recomputation_analysis.saturation_rows(64)
    diffuse, saturated = rows[0], next(r for r in rows if r["remainder_up_to"] == 1e-8)
    assert diffuse["blockwise_float32_median_error"] < 1e-5
    assert saturated["dense_float32_median_error"] < 1e-3
    assert saturated["blockwise_float32_median_error"] > 1


def test_validation_cases_match_finite_differences_for_one_block_size(monkeypatch):
    monkeypatch.setattr(blockwise_validation, "FINITE_DIFFERENCE_BLOCKS", ((2, 3),))
    for row in blockwise_validation.finite_difference_rows():
        if row["exactly_zero"]:
            assert row["max_absolute"] < 1e-8
        else:
            assert row["normalized"] < 1e-8, row


@pytest.mark.parametrize("name", blockwise_learning.MODELS)
def test_blockwise_training_reproduces_dense_training(name):
    observed = []
    dense, metrics = train(name, 0, steps=30)
    curve, _ = train(BLOCKWISE + name, 0, steps=30, observe=lambda *a: observed.append(a[0]))
    assert observed == list(range(1, 31))
    assert dense[-1]["validation_loss"] < dense[0]["validation_loss"]
    for a, b in zip(dense, curve):
        assert a.keys() == b.keys()
        for key in a:
            assert a[key] == pytest.approx(b[key], rel=1e-12)
    assert "target_attention" in metrics


def test_learning_gradient_errors_and_steps():
    _, errors, weights = blockwise_learning.run_model("multi-query", 0, steps=2)
    assert len(errors) == 1 and errors[0]["normalized"] < 1e-14
    assert set(weights) == {f"{n}.weight" for n in ("query", "key", "value", "output")}
    rows = blockwise_learning.step_rows(((9, 4),), repeats=2)
    assert len(rows) == 6
