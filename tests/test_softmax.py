"""Mathematical and numerical tests for ``softmax``."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from attention import softmax

DTYPES = [np.float16, np.float32, np.float64]


def exact_softmax(row: np.ndarray) -> np.ndarray:
    """Evaluate the textbook definition with 50 significant digits."""
    with localcontext() as context:
        context.prec = 50
        exponentials = [Decimal(float(value)).exp() for value in row]
        total = sum(exponentials)
        return np.array([float(value / total) for value in exponentials])


def test_hand_computed_values():
    # exp(ln i) = i, hence p = (1, 2, 3) / 6.
    result = softmax(np.log([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result, [1 / 6, 2 / 6, 3 / 6], rtol=1e-15)


def test_equal_logits_are_uniform():
    np.testing.assert_array_equal(softmax(np.full(8, 3.7)), np.full(8, 0.125))


@pytest.mark.parametrize("dtype", DTYPES)
def test_matches_high_precision_reference(dtype):
    # Shifted logits carry an absolute error of order u * max|x|, which exp turns into
    # a relative error; normalisation adds a term of order n * u. The bound below
    # combines both, plus one half-unit of the smallest subnormal for float16 output.
    logits = np.random.default_rng(0).uniform(-6, 6, size=(20, 32)).astype(dtype)
    exact = np.array([exact_softmax(row) for row in logits])
    accumulation = np.float32 if dtype == np.float16 else dtype
    rtol = np.finfo(dtype).eps + (32 + 2 * 12) * np.finfo(accumulation).eps
    atol = np.finfo(dtype).smallest_subnormal
    np.testing.assert_allclose(
        softmax(logits).astype(np.float64), exact, rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_shape_dtype_and_normalisation(dtype):
    logits = np.random.default_rng(1).normal(size=(3, 5, 16)).astype(dtype)
    result = softmax(logits)
    assert result.shape == logits.shape
    assert result.dtype == dtype
    assert (result >= 0).all()
    # Rounding n probabilities that sum to one perturbs the sum by at most about n * u.
    np.testing.assert_allclose(
        result.sum(axis=-1, dtype=np.float64), 1.0, atol=16 * np.finfo(dtype).eps
    )


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_axis(axis):
    logits = np.random.default_rng(2).normal(size=(3, 4, 5))
    expected = np.moveaxis(softmax(np.moveaxis(logits, axis, -1)), -1, axis)
    np.testing.assert_allclose(softmax(logits, axis=axis), expected, rtol=1e-14)


def test_translation_invariance():
    logits = np.array([-1.5, 0.25, 2.0, 0.0])
    # The offset is a power of two, so the shifted logits are exact.
    np.testing.assert_array_equal(softmax(logits + 1024.0), softmax(logits))


def test_permutation_equivariance():
    rng = np.random.default_rng(3)
    logits, order = rng.normal(size=32), rng.permutation(32)
    np.testing.assert_allclose(softmax(logits[order]), softmax(logits)[order], rtol=1e-14)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_extreme_equal_logits(dtype, sign):
    # exp overflows (sign > 0) or underflows to 0/0 (sign < 0) without the shift.
    logits = np.full(4, sign * np.finfo(dtype).max, dtype=dtype)
    np.testing.assert_array_equal(softmax(logits), np.full(4, 0.25, dtype=dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_full_dynamic_range(dtype):
    # max - (-max) overflows float32 and float64; the limit is a one-hot vector.
    limit = np.finfo(dtype).max
    result = softmax(np.array([limit, -limit, 0.0], dtype=dtype))
    np.testing.assert_array_equal(result, [1.0, 0.0, 0.0])


def test_large_offset_keeps_small_differences():
    logits = np.array([10000.0, 10000.0 + np.log(3.0)])
    np.testing.assert_allclose(softmax(logits), [0.25, 0.75], rtol=1e-11)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mask_equals_softmax_over_the_support(dtype):
    logits = np.array([1.0, 50.0, -0.5, 2.0], dtype=dtype)
    mask = np.array([True, False, True, True])
    result = softmax(logits, mask=mask)
    assert result[1] == 0.0
    np.testing.assert_array_equal(result[mask], softmax(logits[mask]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_support_is_zero(dtype):
    logits = np.ones((2, 3), dtype=dtype)
    result = softmax(logits, mask=np.array([[False] * 3, [True] * 3]))
    np.testing.assert_array_equal(result[0], 0.0)
    np.testing.assert_allclose(result[1], 1 / 3, rtol=np.finfo(dtype).eps)


def test_negative_infinity_is_equivalent_to_masking():
    logits = np.array([[0.3, -np.inf, 1.2], [-np.inf] * 3])
    filled = np.where(np.isinf(logits), 0.0, logits)
    np.testing.assert_array_equal(
        softmax(logits), softmax(filled, mask=np.isfinite(logits))
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_undefined_logits_raise_only_when_unmasked(bad):
    logits = np.array([0.0, bad, 0.0])
    with pytest.raises(ValueError, match="undefined"):
        softmax(logits)
    result = softmax(logits, mask=np.array([True, False, True]))
    np.testing.assert_array_equal(result, [0.5, 0.0, 0.5])


@pytest.mark.parametrize("bad", [np.arange(3), np.ones(3, dtype=complex), [True, False]])
def test_unsupported_dtype_raises(bad):
    with pytest.raises(TypeError, match="float16, float32 or float64"):
        softmax(bad)


def test_scalar_and_bad_mask_shape_raise():
    with pytest.raises(ValueError, match="at least one dimension"):
        softmax(np.float64(1.0))
    with pytest.raises(ValueError, match="not broadcastable"):
        softmax(np.zeros((2, 3)), mask=np.ones((2, 2), dtype=bool))


def test_input_is_not_modified():
    logits = np.array([1.0, 2.0, 3.0])
    softmax(logits, mask=np.array([True, False, True]))
    np.testing.assert_array_equal(logits, [1.0, 2.0, 3.0])
