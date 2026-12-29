"""Tests for the linear and query/key/value projections."""

import numpy as np
import pytest

from attention import LinearProjection, QKVProjection

DTYPES = [np.float16, np.float32, np.float64]


def test_hand_computed_affine_map():
    # (1, 2) W = (1*1 + 2*4, 1*2 + 2*5, 1*3 + 2*6) = (9, 12, 15), plus b.
    projection = LinearProjection(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), np.array([1.0, 0.0, -1.0])
    )
    np.testing.assert_array_equal(projection(np.array([[1.0, 2.0]])), [[10.0, 12.0, 14.0]])
    assert (projection.d_in, projection.d_out) == (2, 3)


def test_linearity():
    rng = np.random.default_rng(0)
    projection = LinearProjection.initialize(6, 4, rng, dtype=np.float64)
    x, y = rng.normal(size=(2, 5, 6))
    np.testing.assert_allclose(
        projection(2.0 * x - 3.0 * y),
        2.0 * projection(x) - 3.0 * projection(y),
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
def test_shape_and_dtype(dtype, batch):
    projection = LinearProjection.initialize(
        6, 4, np.random.default_rng(0), bias=True, dtype=dtype
    )
    result = projection(np.ones((*batch, 5, 6), dtype=dtype))
    assert result.shape == (*batch, 5, 4)
    assert result.dtype == dtype


def test_glorot_uniform_statistics():
    weight = LinearProjection.initialize(
        400, 200, np.random.default_rng(0), dtype=np.float64
    ).weight
    limit = np.sqrt(6 / 600)
    assert np.abs(weight).max() <= limit
    # Var U(-a, a) = a^2 / 3 = 2 / (d_in + d_out). With 80000 samples the relative
    # standard error of the variance is sqrt(0.8 / 80000) = 0.3 %; allow five of them.
    np.testing.assert_allclose(weight.var(), 2 / 600, rtol=0.016)
    assert abs(weight.mean()) < 5 * np.sqrt(2 / 600 / 80000)


def test_initialisation_is_deterministic_and_consistent_across_dtypes():
    def weight(dtype):
        return LinearProjection.initialize(
            5, 3, np.random.default_rng(1), dtype=dtype
        ).weight

    np.testing.assert_array_equal(weight(np.float64), weight(np.float64))
    np.testing.assert_array_equal(weight(np.float32), weight(np.float64).astype(np.float32))


def test_float16_accumulates_in_float32():
    # Partial sums reach 80000 > 65504, but the result 20000 is representable.
    projection = LinearProjection(np.array([[200.0], [200.0], [-300.0]], dtype=np.float16))
    x = np.full((1, 3), 200, dtype=np.float16)
    np.testing.assert_array_equal(projection(x), np.array([[20000]], dtype=np.float16))


def test_unrepresentable_float16_result_raises():
    projection = LinearProjection(np.array([[300.0]], dtype=np.float16))
    with pytest.raises(FloatingPointError, match="overflowed"):
        projection(np.array([[300.0]], dtype=np.float16))


def test_qkv_projection_applies_each_matrix_to_its_source():
    rng = np.random.default_rng(2)
    projection = QKVProjection.initialize(6, 5, 4, 3, rng, dtype=np.float64)
    x, source = rng.normal(size=(2, 6)), rng.normal(size=(7, 5))
    query, key, value = projection(x, source)
    np.testing.assert_allclose(query, x @ projection.query.weight, rtol=1e-14)
    np.testing.assert_allclose(key, source @ projection.key.weight, rtol=1e-14)
    np.testing.assert_allclose(value, source @ projection.value.weight, rtol=1e-14)
    assert (query.shape, key.shape, value.shape) == ((2, 4), (7, 4), (7, 3))


def test_invalid_parameters_raise():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="non-empty shape"):
        LinearProjection(np.ones(3))
    with pytest.raises(ValueError, match="bias must have shape"):
        LinearProjection(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError, match="weight contains NaN"):
        LinearProjection(np.full((2, 3), np.nan))
    with pytest.raises(TypeError, match="share one dtype"):
        LinearProjection(np.ones((2, 3)), np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="must be positive"):
        LinearProjection.initialize(0, 3, rng)
    with pytest.raises(TypeError, match="float16, float32 or float64"):
        LinearProjection.initialize(2, 3, rng, dtype=np.int64)


def test_inconsistent_qkv_dimensions_raise():
    def linear(d_in, d_out):
        return LinearProjection(np.ones((d_in, d_out)))

    with pytest.raises(ValueError, match="output dimension d_k"):
        QKVProjection(linear(4, 3), linear(4, 2), linear(4, 3))
    with pytest.raises(ValueError, match="share the input dimension"):
        QKVProjection(linear(4, 3), linear(4, 3), linear(5, 3))


def test_invalid_input_raises():
    projection = LinearProjection(np.ones((2, 3)))
    with pytest.raises(ValueError, match="x must have shape"):
        projection(np.ones((4, 3)))
    with pytest.raises(ValueError, match="x must have shape"):
        projection(np.ones(2))
    with pytest.raises(ValueError, match="x contains NaN"):
        projection(np.array([[np.inf, 0.0]]))
    with pytest.raises(TypeError, match="share one dtype"):
        projection(np.ones((4, 2), dtype=np.float32))
