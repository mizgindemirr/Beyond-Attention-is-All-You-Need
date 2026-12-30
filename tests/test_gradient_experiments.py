"""Tests of the gradient dynamics experiments and of their stored results."""

import csv
from pathlib import Path

import numpy as np
import pytest

from experiments import (
    backward_cost,
    gradient_scaling,
    head_gradient_analysis,
    sequence_gradient_analysis,
    shared_kv_gradients,
    temperature_analysis,
)
from experiments.replicates import summarise

RESULTS = Path(gradient_scaling.__file__).parent / "results"


def load(name, *keys):
    """Return ``{(key values..., metric): mean}`` of a stored summary."""
    with (RESULTS / f"{name}.csv").open(encoding="utf-8") as handle:
        return {
            (*(row[k] for k in keys), row["metric"]): float(row["mean"])
            for row in csv.DictReader(handle)
        }


def test_summarise():
    rows = summarise({"x": 1}, [{"a": 1.0}, {"a": 3.0}])
    assert rows == [
        {"x": 1, "metric": "a", "mean": 2.0, "std": pytest.approx(2**0.5), "replicates": 2}
    ]
    with pytest.raises(ValueError, match="two replicates"):
        summarise({}, [{"a": 1.0}])


def test_jacobian_norm_predicts_score_gradient_of_the_linear_loss():
    # E |dL/dZ|^2 = d_v sum_t |J_t|^2 over R and V, for fixed queries and keys.
    rng = np.random.default_rng(0)
    q, k, _, _ = gradient_scaling.draw(rng, 16)
    squares, predictions = [], []
    for _ in range(300):
        _, _, v, r = gradient_scaling.draw(rng, 16)
        metrics = gradient_scaling.attention_gradient_metrics(q, k, v, r, 1.0, "linear")
        squares.append(metrics["grad_scores"] ** 2)
        predictions.append(metrics["predicted_scores"] ** 2)
    error = np.std(squares) / np.sqrt(len(squares))
    assert abs(np.mean(squares) - np.mean(predictions)) < 4 * error
    assert error < 0.03 * np.mean(squares)


def assert_reproduces(name, rows, *keys):
    stored = load(name, *keys)
    for row in rows:
        configuration = (row[k] for k in keys)
        # write_csv stores floats with ten significant digits, 1.0 as "1".
        texts = (f"{c:.10g}" if isinstance(c, float) else str(c) for c in configuration)
        expected = stored[(*texts, row["metric"])]
        assert row["mean"] == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_stored_results_are_reproducible():
    # Random streams depend on the configuration, so parts can be recomputed.
    rows = gradient_scaling.run_experiment(key_dimensions=(16,))
    assert_reproduces("gradient_scaling", rows, "d_k", "loss", "variant")
    rows = temperature_analysis.run_experiment()
    assert_reproduces("temperature_analysis", rows, "temperature")
    rows = sequence_gradient_analysis.run_experiment(lengths=(16, 64))
    assert_reproduces("sequence_gradient_analysis", rows, "causal", "length")


def test_scaling_conclusions():
    stored = load("gradient_scaling", "d_k", "loss", "variant")
    small, large = ("16", "linear"), ("1024", "linear")
    # Scaled attention: no trend. Unscaled: scores shrink while queries grow.
    for metric in ("grad_query", "grad_scores", "jacobian_norm"):
        ratio = stored[(*large, "scaled", metric)] / stored[(*small, "scaled", metric)]
        assert ratio == pytest.approx(1, abs=0.05)
    ratio = {
        m: stored[(*large, "unscaled", m)] / stored[(*small, "unscaled", m)]
        for m in ("grad_query", "grad_scores", "jacobian_norm", "query_norm_median")
    }
    assert ratio["grad_query"] > 3 and ratio["grad_scores"] < 0.5
    assert ratio["jacobian_norm"] < 0.3 and ratio["query_norm_median"] < 0.05


def test_head_layers_keep_unit_variance_and_the_requested_similarity():
    for condition, rho in (("attention", 0.5), ("all", 0.9), ("graded_all", None)):
        layer = head_gradient_analysis.mixed_layer(condition, rho, np.random.default_rng(1))
        d, h = head_gradient_analysis.D_MODEL, head_gradient_analysis.HEADS
        heads = layer.projection.query.weight.reshape(d, h, -1).swapaxes(0, 1)
        assert np.var(heads) * d == pytest.approx(1, abs=0.06)
        cosine = np.sum(heads[0] * heads[-1]) / np.prod(np.linalg.norm(heads[[0, -1]], axis=(1, 2)))
        assert cosine == pytest.approx(0.0 if rho is None else rho**2, abs=0.07)
    identical = head_gradient_analysis.mixed_layer("all", 1.0, np.random.default_rng(2))
    output = identical.output_projection.weight.reshape(h, -1, d)
    np.testing.assert_array_equal(output[0], output[3])


def test_accumulation_follows_the_correlation_formula():
    metrics = shared_kv_gradients.measure(8, 2, identical=True, replicate=0)
    assert metrics["accumulation_key"] == pytest.approx(4)
    assert metrics["cosine_value"] == pytest.approx(1)
    assert metrics["query_deviation"] < 1e-14
    stored = load("shared_kv_gradients", "num_heads", "num_kv_heads", "query_heads")
    for heads in (2, 4, 8, 16):
        for name in ("key", "value"):
            value = stored[(str(heads), "1", "independent", f"accumulation_{name}")]
            assert value == pytest.approx(heads**0.5, rel=0.05)


def test_backward_cost_context_matches_theory():
    # Two repeats only: the timings are not evaluated.
    for name in backward_cost.MECHANISMS:
        row = backward_cost.measure(name, 48, warmup=0, repeats=2)
        assert row["context_bytes"] == row["theoretical_context_bytes"]
        assert row["flops_ratio"] == pytest.approx(2, abs=0.05)
