"""Finite-difference checks of every mechanism, and tests of the checking tools."""

import csv
from pathlib import Path

import numpy as np
import pytest

from attention.backward import compare_gradients, numerical_gradient
from experiments import gradient_checking as experiment

CASES = {case.name: case for case in experiment.build_cases()}


def test_numerical_gradient_of_known_functions():
    x = np.random.default_rng(0).normal(size=(3, 4))
    np.testing.assert_allclose(numerical_gradient(lambda a: np.sum(a**2), x), 2 * x, atol=1e-9)
    sine = numerical_gradient(lambda a: np.sum(np.sin(a)), x)
    np.testing.assert_allclose(sine, np.cos(x), atol=1e-9)


def test_truncation_error_is_quadratic():
    x = np.array([0.7])
    errors = [
        abs(numerical_gradient(lambda a: np.exp(a[0]), x, h)[0] - np.exp(0.7))
        for h in (1e-1, 1e-2)
    ]
    assert errors[0] == pytest.approx(np.exp(0.7) * 1e-2 / 6, rel=1e-2)
    assert errors[0] / errors[1] == pytest.approx(100, rel=1e-2)


def test_numerical_gradient_leaves_the_argument_unchanged_and_validates():
    x = np.arange(3.0)
    numerical_gradient(lambda a: a.sum(), x)
    np.testing.assert_array_equal(x, np.arange(3.0))
    with pytest.raises(TypeError, match="float64"):
        numerical_gradient(lambda a: a.sum(), x.astype(np.float32))
    with pytest.raises(ValueError, match="step"):
        numerical_gradient(lambda a: a.sum(), x, 0.0)


def test_error_measures():
    r = np.array([3.0, 4.0, 0.0])
    same = compare_gradients(r, r)
    assert same[:4] == (0, 0, 0, 0) and same.cosine_similarity == pytest.approx(1)
    doubled = compare_gradients(2 * r, r)
    assert doubled.max_absolute == 4 and doubled.mean_absolute == pytest.approx(7 / 3)
    assert doubled.max_relative == 0.5 and doubled.normalized == pytest.approx(1 / 3)
    assert doubled.cosine_similarity == pytest.approx(1)  # blind to a wrong scale
    opposite = compare_gradients(-r, r)
    assert opposite.normalized == 1 and opposite.cosine_similarity == pytest.approx(-1)
    # An error at a zero entry is measured relative to floor * max |r|.
    near_zero = compare_gradients(r + [0, 0, 1e-6], r)
    assert near_zero.max_relative == pytest.approx(1e-6 / 4e-3)
    assert compare_gradients(np.zeros(2), np.zeros(2)) == (0, 0, 0, 0, 1)
    assert compare_gradients(np.ones(2), np.zeros(2)).cosine_similarity == 0
    with pytest.raises(ValueError, match="shapes differ"):
        compare_gradients(r, r[:2])


@pytest.mark.parametrize("name", CASES)
def test_mechanism_matches_central_differences(name):
    # With h = 1e-5 and losses of order 10 the truncation error is about 1e-9 and the
    # rounding error eps * |L| / h about 2e-10 per evaluation.
    case = CASES[name]
    upstream = case.upstream()
    manual = case.gradients(case.variables, upstream)
    assert manual.keys() == case.variables.keys()
    for variable, value in case.variables.items():

        def loss(array):
            return np.sum(upstream * case.evaluate({**case.variables, variable: array}))

        error = compare_gradients(manual[variable], numerical_gradient(loss, value))
        assert error.max_absolute < 1e-8, (variable, error)
        if variable in experiment.EXACTLY_ZERO:
            assert np.abs(manual[variable]).max() < 1e-13
        else:
            assert error.normalized < 1e-8, (variable, error)
            assert error.cosine_similarity > 1 - 1e-12, (variable, error)


def test_check_detects_wrong_gradients():
    # The check must not pass if one contribution is missing.
    case = CASES["grouped-query (causal, padded)"]
    upstream = case.upstream()
    wrong = case.gradients(case.variables, upstream)["key.weight"].copy()
    wrong[0, 0] *= 1 + 1e-6

    def loss(array):
        return np.sum(upstream * case.evaluate({**case.variables, "key.weight": array}))

    numeric = numerical_gradient(loss, case.variables["key.weight"])
    correct = case.gradients(case.variables, upstream)["key.weight"]
    baseline = compare_gradients(correct, numeric).normalized
    assert compare_gradients(wrong, numeric).normalized > 5 * baseline


def test_stored_results_cover_all_mechanisms_and_show_both_error_regimes():
    path = Path(experiment.RESULTS) / "gradient_checking.csv"
    with path.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["exactly_zero"] == "False"]
    assert {r["mechanism"] for r in rows} == set(CASES)
    worst = {
        step: max(float(r["max_absolute"]) for r in rows if float(r["step"]) == step)
        for step in {float(r["step"]) for r in rows}
    }
    steps = sorted(worst)
    by_exponent = {round(-np.log10(s)): worst[s] for s in steps}
    assert by_exponent[2] / by_exponent[3] == pytest.approx(100, rel=0.05)  # h^2
    assert 3 < by_exponent[9] / by_exponent[8] < 30  # 1/h
    assert min(worst.values()) == by_exponent[5]
