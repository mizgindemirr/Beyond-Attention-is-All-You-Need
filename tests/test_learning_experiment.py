"""Tests of the associative recall task and of the training loop."""

import csv
from pathlib import Path

import numpy as np
import pytest

from attention.backward import numerical_gradient
from experiments import learning_experiment as experiment
from experiments.layer_parameters import (
    get_parameter_gradients,
    get_parameters,
    with_parameters,
)

RESULTS = Path(experiment.RESULTS)


def combinations(data):
    return data.keys * experiment.VALUES + data.values


def test_sequences_are_valid_and_held_out_pairs_never_occur():
    data = experiment.sample(4000, np.random.default_rng(0))
    assert all(len(set(row)) == experiment.PAIRS for row in data.keys)
    assert (data.values != experiment.held_out_value(data.keys)).all()
    assert len(np.unique(combinations(data))) == 16 * 7  # all other combinations occur
    counts = np.bincount(data.target, minlength=8)
    assert counts.min() > 400  # the queried position is uniform
    held_out = experiment.sample(500, np.random.default_rng(1), held_out=True)
    rows = np.arange(500)
    queried = held_out.keys[rows, held_out.target]
    np.testing.assert_array_equal(held_out.labels, experiment.held_out_value(queried))


def test_training_and_validation_are_disjoint():
    training, validation = experiment.split(np.random.default_rng(2))
    assert len(training.keys) == experiment.TRAIN
    assert len(validation.keys) == experiment.VALIDATION
    sets = [{tuple(sorted(row)) for row in combinations(d)} for d in (training, validation)]
    assert not sets[0] & sets[1]


def test_tokens():
    data = experiment.Dataset(np.array([[3, 5]]), np.array([[1, 7]]), np.array([1]))
    x = data.tokens()
    assert x.shape == (1, 3, 24) and x.sum() == 5
    assert x[0, 0, 3] == x[0, 0, 16 + 1] == x[0, 1, 5] == x[0, 1, 16 + 7] == x[0, 2, 5] == 1
    assert (x[0, 2, 16:] == 0).all()  # the query token does not reveal the value
    assert (data.tokens(blind=True)[0, 2] == 0).all()
    np.testing.assert_array_equal(data.labels, [7])


def test_cross_entropy_gradient():
    rng = np.random.default_rng(3)
    logits, labels = rng.normal(size=(5, 8)), rng.integers(8, size=5)
    _, gradient = experiment.cross_entropy(logits, labels)
    numeric = numerical_gradient(lambda z: experiment.cross_entropy(z, labels)[0], logits)
    np.testing.assert_allclose(gradient, numeric, atol=1e-10)
    loss, _ = experiment.cross_entropy(np.array([[1e4, 0.0]]), np.array([1]))
    assert loss == pytest.approx(1e4)


@pytest.mark.parametrize("name", experiment.MODELS)
def test_training_loss_gradient(name):
    rng = np.random.default_rng(4)
    layer, forward, backward = experiment.build_model(name, rng)
    data = experiment.sample(6, rng)
    x, labels = data.tokens(), data.labels
    _, gradients = experiment.loss_and_gradients(layer, forward, backward, x, labels)
    manual = get_parameter_gradients(gradients)
    parameters = get_parameters(layer)
    step = 1e-5
    for key, gradient in manual.items():
        direction = rng.normal(size=gradient.shape)  # directional derivative
        above, below = (
            experiment.evaluate(
                with_parameters(layer, {**parameters, key: parameters[key] + s * direction}),
                x,
                labels,
            )[0]
            for s in (step, -step)
        )
        expected = np.sum(gradient * direction)
        assert (above - below) / (2 * step) == pytest.approx(expected, abs=1e-8)


def test_bag_of_values_baseline():
    data = experiment.Dataset(
        np.array([[0, 1, 2], [0, 1, 2]]), np.array([[4, 4, 1], [2, 3, 5]]), np.array([0, 1])
    )
    result = experiment.baseline_accuracies(data)
    assert result["bag_of_values_accuracy"] == pytest.approx((1 + 1 / 3) / 2)


def test_short_training_is_deterministic_and_reduces_the_loss():
    curve, metrics = experiment.train("multi-query", 0, steps=200)
    again, _ = experiment.train("multi-query", 0, steps=200)
    assert curve == again
    assert metrics["validation_loss"] < metrics["untrained_loss"]


def test_stored_results_support_the_conclusions():
    with (RESULTS / "learning_summary.csv").open(encoding="utf-8") as handle:
        stored = {
            (r["model"], r["metric"]): float(r["mean"]) for r in csv.DictReader(handle)
        }
    for model in ("multi-head", "grouped-query", "multi-query"):
        assert stored[model, "untrained_accuracy"] < 0.2
        assert stored[model, "validation_accuracy"] > 0.99
        assert stored[model, "held_out_accuracy"] > 0.98
        assert stored[model, "redirected_new_accuracy"] > 0.99
        assert stored[model, "redirected_old_accuracy"] < 0.2
    # Without the query the model cannot beat the best query-independent predictor.
    blind = stored["multi-head (blind)", "validation_accuracy"]
    assert blind == pytest.approx(stored["multi-head", "bag_of_values_accuracy"], abs=0.03)
    # The window contains the target in half of the sequences.
    assert stored["sliding-window", "validation_accuracy"] == pytest.approx(4 / 7, abs=0.03)
