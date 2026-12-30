"""Tests of the backward passes of the linear projections."""

import numpy as np
import pytest

from attention import LinearProjection, QKVProjection
from attention.backward import linear_projection_backward, qkv_projection_backward

DTYPES = [np.float16, np.float32, np.float64]


def test_matches_hand_computed_gradients():
    projection = LinearProjection(np.array([[1.0, 2.0], [3.0, 4.0]]), np.zeros(2))
    x, g = np.array([[1.0, 1.0], [2.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])
    result = linear_projection_backward(projection, x, g)
    np.testing.assert_array_equal(result.input, [[1, 3], [2, 4]])  # rows of W^T
    np.testing.assert_array_equal(result.parameters.weight, [[1, 2], [1, 0]])  # X^T G
    np.testing.assert_array_equal(result.parameters.bias, [1, 1])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
def test_parameters_sum_over_batch_and_positions(dtype, batch):
    rng = np.random.default_rng(0)
    projection = LinearProjection.initialize(4, 6, rng, bias=True, dtype=dtype)
    x = rng.integers(-3, 4, size=(*batch, 5, 4)).astype(dtype)
    g = rng.integers(-3, 4, size=(*batch, 5, 6)).astype(dtype)
    result = linear_projection_backward(projection, x, g)
    assert result.input.shape == x.shape and result.input.dtype == dtype
    # Small integers are exact in every dtype.
    np.testing.assert_array_equal(
        result.parameters.weight, np.einsum("nli,nlj->ij", x.reshape(-1, 5, 4), g.reshape(-1, 5, 6))
    )
    np.testing.assert_array_equal(result.parameters.bias, g.reshape(-1, 6).sum(axis=0))


def test_no_bias_gives_none():
    projection = LinearProjection.initialize(4, 6, np.random.default_rng(1), dtype=np.float64)
    result = linear_projection_backward(projection, np.ones((5, 4)), np.ones((5, 6)))
    assert result.parameters.bias is None


def test_adjoint_identity():
    # <G, X W> = <G W^T, X> = <X^T G, W>
    rng = np.random.default_rng(2)
    projection = LinearProjection.initialize(4, 6, rng, dtype=np.float64)
    x, g = rng.normal(size=(3, 5, 4)), rng.normal(size=(3, 5, 6))
    result = linear_projection_backward(projection, x, g)
    value = np.sum(g * projection(x))
    assert np.sum(result.input * x) == pytest.approx(value, rel=1e-12)
    assert np.sum(result.parameters.weight * projection.weight) == pytest.approx(value, rel=1e-12)


def test_self_attention_adds_three_contributions():
    rng = np.random.default_rng(3)
    projection = QKVProjection.initialize(4, 4, 6, 5, rng, bias=True, dtype=np.float64)
    x = rng.normal(size=(2, 7, 4))
    gradients = [rng.normal(size=(2, 7, d)) for d in (6, 6, 5)]
    shared = qkv_projection_backward(projection, x, None, *gradients)
    separate = qkv_projection_backward(projection, x, x, *gradients)
    assert shared.source is None
    np.testing.assert_allclose(shared.input, separate.input + separate.source, atol=1e-13)
    parts = [
        linear_projection_backward(p, x, g)
        for p, g in zip((projection.query, projection.key, projection.value), gradients)
    ]
    np.testing.assert_allclose(separate.input, parts[0].input, atol=1e-13)
    np.testing.assert_allclose(separate.source, parts[1].input + parts[2].input, atol=1e-13)
    for name, part in zip(("query", "key", "value"), parts):
        np.testing.assert_array_equal(getattr(shared, name).weight, part.parameters.weight)


def test_cross_attention_keeps_sequences_apart():
    rng = np.random.default_rng(4)
    projection = QKVProjection.initialize(4, 3, 6, 5, rng, dtype=np.float32)
    x, source = np.ones((2, 7, 4), np.float32), np.ones((2, 9, 3), np.float32)
    zero_k, zero_v = np.zeros((2, 9, 6), np.float32), np.zeros((2, 9, 5), np.float32)
    result = qkv_projection_backward(
        projection, x, source, np.ones((2, 7, 6), np.float32), zero_k, zero_v
    )
    assert result.input.shape == x.shape and result.source.shape == source.shape
    assert (result.source == 0).all() and (result.input != 0).any()


def test_invalid_arguments_raise():
    rng = np.random.default_rng(5)
    projection = LinearProjection.initialize(4, 6, rng, dtype=np.float64)
    x, g = np.ones((5, 4)), np.ones((5, 6))
    with pytest.raises(ValueError, match="grad_output must have shape"):
        linear_projection_backward(projection, x, g[:4])
    with pytest.raises(ValueError, match="x must have shape"):
        linear_projection_backward(projection, x[:, :3], g)
    with pytest.raises(TypeError, match="share one dtype"):
        linear_projection_backward(projection, x.astype(np.float32), g)
    qkv = QKVProjection.initialize(4, 3, 6, 5, rng, dtype=np.float64)
    with pytest.raises(ValueError, match="x must have shape"):  # d_query != d_source
        qkv_projection_backward(qkv, x, None, g, g, np.ones((5, 5)))
    huge = LinearProjection(np.full((1, 1), 1e30, np.float32))
    with pytest.raises(FloatingPointError, match="projection input"):
        linear_projection_backward(
            huge, np.ones((1, 1), np.float32), np.full((1, 1), 1e30, np.float32)
        )
