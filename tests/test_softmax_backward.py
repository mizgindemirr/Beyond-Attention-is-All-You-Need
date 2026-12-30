"""Tests of the softmax derivative."""

import tracemalloc
from decimal import Decimal, localcontext

import numpy as np
import pytest

from attention import softmax
from attention.backward import softmax_backward, softmax_jacobian, softmax_jvp

DTYPES = [np.float16, np.float32, np.float64]


def test_matches_hand_computed_value():
    # p = (1/4, 3/4), g = (1, 5): <p, g> = 4, J g = (1/4 * -3, 3/4 * 1).
    p = np.array([0.25, 0.75])
    np.testing.assert_allclose(softmax_backward(p, np.array([1.0, 5.0])), [-0.75, 0.75])


def test_jacobian_matches_definition():
    p = softmax(np.random.default_rng(0).normal(size=(3, 6)))
    explicit = np.stack([np.diag(row) - np.outer(row, row) for row in p])
    np.testing.assert_allclose(softmax_jacobian(p), explicit, atol=1e-17)


@pytest.mark.parametrize("masked", [False, True])
def test_products_match_explicit_jacobian(masked):
    rng = np.random.default_rng(1)
    logits, u = rng.normal(size=(2, 5, 8))
    mask = rng.random((5, 8)) < 0.6 if masked else None
    p = softmax(logits, mask=mask)
    expected = np.einsum("tij,tj->ti", softmax_jacobian(p), u)
    np.testing.assert_allclose(softmax_backward(p, u), expected, atol=1e-16)
    np.testing.assert_allclose(softmax_jvp(p, u), expected, atol=1e-16)


def test_vjp_and_jvp_are_adjoint():
    rng = np.random.default_rng(2)
    logits, u, w = rng.normal(size=(3, 4, 16))
    p = softmax(logits)
    left = np.sum(u * softmax_jvp(p, w))
    assert left == pytest.approx(np.sum(softmax_backward(p, u) * w), rel=1e-13)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_axis(axis):
    rng = np.random.default_rng(3)
    logits, g = rng.normal(size=(2, 3, 4, 5))
    actual = softmax_backward(softmax(logits, axis=axis), g, axis=axis)
    moved = softmax_backward(
        softmax(np.moveaxis(logits, axis, -1)), np.moveaxis(g, axis, -1)
    )
    np.testing.assert_allclose(actual, np.moveaxis(moved, -1, axis), rtol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_entries_and_rows_have_zero_gradient(dtype):
    rng = np.random.default_rng(4)
    mask = rng.random((6, 10)) < 0.5
    mask[2] = False
    p = softmax(rng.normal(size=(6, 10)).astype(dtype), mask=mask)
    # A large upstream gradient at masked positions must not leak into other entries.
    g = np.where(mask, rng.normal(size=(6, 10)), 1e4).astype(dtype)
    gradient = softmax_backward(p, g)
    assert gradient.dtype == dtype
    assert (gradient[~mask] == 0).all() and (gradient[2] == 0).all()
    clean = softmax_backward(p, np.where(mask, g, 0).astype(dtype))
    np.testing.assert_array_equal(gradient, clean)


def test_constant_upstream_gradient_gives_exactly_zero():
    p = softmax(np.random.default_rng(5).normal(size=(4, 9)).astype(np.float32))
    assert (softmax_backward(p, np.full((4, 9), 1e6, np.float32)) == 0).all()


@pytest.mark.parametrize("gap", [5.0, 40.0, 300.0])
def test_saturated_softmax_keeps_relative_accuracy(gap):
    # The gradient of the dominant entry is p_0 p_1 (g_0 - g_1). Evaluating
    # p_0 (g_0 - <p, g>) literally would cancel completely for gap >= 40.
    p = softmax(np.array([0.0, -gap]))
    gradient = softmax_backward(p, np.array([2.0, 0.5]))
    with localcontext() as context:
        context.prec = 50
        e = Decimal(-gap).exp()
        expected = float(Decimal("1.5") * e / (1 + e) ** 2)
    np.testing.assert_allclose(gradient, [expected, -expected], rtol=1e-13)
    assert gradient[0] > 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_sums_to_zero(dtype):
    rng = np.random.default_rng(6)
    p = softmax(rng.normal(size=(5, 32)).astype(dtype))
    gradient = softmax_backward(p, rng.normal(size=(5, 32)).astype(dtype))
    assert np.abs(gradient.astype(np.float64).sum(axis=-1)).max() < 8 * np.finfo(dtype).eps


def test_no_jacobian_is_allocated():
    n = 4096  # the Jacobian would take 128 MiB
    p, g = np.full(n, 1 / n), np.random.default_rng(7).normal(size=n)
    tracemalloc.start()
    try:
        softmax_backward(p, g)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * g.nbytes


def test_overflow_and_invalid_arguments_raise():
    p = np.array([0.5, 0.5])
    largest = np.finfo(np.float64).max
    with pytest.raises(FloatingPointError, match="overflowed"):
        softmax_backward(p, np.array([largest, -largest]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        softmax_backward(p, np.array([np.nan, 0.0]))
    with pytest.raises(ValueError, match="must have shape"):
        softmax_backward(p, np.ones((2, 2)))
    with pytest.raises(TypeError, match="forward dtype"):
        softmax_backward(p, np.ones(2, np.float32))
    with pytest.raises(ValueError, match="at least one dimension"):
        softmax_jacobian(np.float64(1.0))
    assert softmax_backward(np.zeros((3, 0)), np.zeros((3, 0))).shape == (3, 0)
