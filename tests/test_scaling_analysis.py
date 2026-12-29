"""Tests for the metrics and the reproducibility of the scaling experiment."""

import csv
from pathlib import Path

import numpy as np
import pytest

from attention import softmax
from experiments import scaling_analysis as experiment

RESULTS = Path(experiment.__file__).parent / "results" / "scaling_analysis.csv"


def test_metrics_of_uniform_and_one_hot_distributions():
    # For p = 1/n, J = (I - 11^T / n) / n, whose Frobenius norm is sqrt(n - 1) / n.
    uniform, one_hot = np.full((1, 16), 1 / 16), np.eye(16)[:1]
    np.testing.assert_allclose(experiment.entropy(uniform), np.log(16), rtol=1e-14)
    np.testing.assert_allclose(
        experiment.softmax_jacobian_norm(uniform), np.sqrt(15) / 16, rtol=1e-14
    )
    assert experiment.entropy(one_hot) == 0.0
    assert experiment.softmax_jacobian_norm(one_hot) == 0.0


@pytest.mark.parametrize("spread", [0.1, 1.0, 5.0])
def test_jacobian_norm_matches_explicit_jacobian(spread):
    p = softmax(spread * np.random.default_rng(0).normal(size=(20, 12)))
    explicit = [np.linalg.norm(np.diag(row) - np.outer(row, row)) for row in p]
    np.testing.assert_allclose(experiment.softmax_jacobian_norm(p), explicit, rtol=1e-9)


def test_jacobian_matches_finite_differences():
    logits, h = np.random.default_rng(1).normal(size=6), 1e-6
    columns = [
        (softmax(logits + h * e) - softmax(logits - h * e)) / (2 * h) for e in np.eye(6)
    ]
    np.testing.assert_allclose(
        experiment.softmax_jacobian_norm(softmax(logits)),
        np.linalg.norm(columns),
        rtol=1e-8,
    )


def test_jacobian_norm_is_accurate_near_saturation():
    # For two outcomes J = p (1 - p) [[1, -1], [-1, 1]], so the norm is 2 p (1 - p).
    p = softmax(np.array([[40.0, 0.0]]))
    np.testing.assert_allclose(
        experiment.softmax_jacobian_norm(p), 2 * p[0, 0] * p[0, 1], rtol=1e-14
    )


def test_stored_results_are_reproducible():
    # Random streams are spawned per key dimension, so a subset can be recomputed.
    with RESULTS.open(encoding="utf-8") as handle:
        stored = [row for row in csv.DictReader(handle) if row["d_k"] == "16"]
    _, summary = experiment.run_experiment(key_dimensions=(16,))
    assert len(summary) == len(stored) == 12
    for actual, expected in zip(summary, stored):
        assert (actual["variant"], actual["metric"]) == (
            expected["variant"],
            expected["metric"],
        )
        for field in ("mean", "std", "reference"):
            np.testing.assert_allclose(actual[field], float(expected[field]), rtol=1e-8)
