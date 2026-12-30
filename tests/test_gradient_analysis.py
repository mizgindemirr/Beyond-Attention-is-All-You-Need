"""Tests of the gradient statistics."""

import numpy as np
import pytest

from attention import softmax
from attention.analysis import (
    gradient_transmission,
    head_gradient_norms,
    head_gradient_redundancy,
    head_gradient_similarity,
    participation_ratio,
    position_norms,
    softmax_jacobian_norm,
    split_head_parameters,
)
from attention.backward import softmax_backward, softmax_jacobian


def test_jacobian_norm_matches_explicit_matrix_and_bounds_the_gradient():
    rng = np.random.default_rng(0)
    p = softmax(4 * rng.normal(size=(20, 9)))
    norm = softmax_jacobian_norm(p)
    np.testing.assert_allclose(norm, np.linalg.norm(softmax_jacobian(p), axis=(1, 2)), rtol=1e-10)
    g = rng.normal(size=(20, 9))
    transmission = gradient_transmission(softmax_backward(p, g), g)
    assert (transmission <= norm * (1 + 1e-12)).all()


def test_transmission_of_uniform_weights_is_one_over_n():
    # J = (I - 11^T/n)/n: a gradient orthogonal to the constant is divided by n.
    p, g = np.full((1, 4), 0.25), np.array([[1.0, -1.0, 2.0, -2.0]])
    np.testing.assert_allclose(gradient_transmission(softmax_backward(p, g), g), [0.25])
    assert np.isnan(gradient_transmission(np.zeros((1, 4)), np.zeros((1, 4)))).all()
    with pytest.raises(ValueError, match="shapes differ"):
        gradient_transmission(np.ones((2, 4)), np.ones((3, 4)))


def test_norms_and_participation():
    g = np.zeros((2, 3, 2))
    g[0, 0] = [3, 4]
    g[1] = 1.0
    np.testing.assert_allclose(position_norms(g), [[5, 0, 0], [np.sqrt(2)] * 3])
    np.testing.assert_allclose(participation_ratio(position_norms(g)), [1, 3])
    np.testing.assert_allclose(head_gradient_norms(g), [5, np.sqrt(6)])
    assert np.isnan(participation_ratio(np.zeros(3)))
    np.testing.assert_allclose(participation_ratio(np.full(3, 1e-200)), 3)  # no underflow


def test_similarity_is_signed_and_redundancy_counts_directions():
    a, b = np.eye(4)[:2].reshape(2, 2, 2)
    heads = np.stack([a, 2 * a, -a, b])
    expected = [[1, 1, -1, 0], [1, 1, -1, 0], [-1, -1, 1, 0], [0, 0, 0, 1]]
    np.testing.assert_allclose(head_gradient_similarity(heads), expected, atol=1e-15)
    redundancy = head_gradient_redundancy(heads)
    np.testing.assert_allclose(redundancy.mean_similarity, [0, 0, -2 / 3, 0], atol=1e-15)
    np.testing.assert_allclose(redundancy.max_similarity, [1, 1, 0, 0], atol=1e-15)
    # Eigenvalues of C/4 are 3/4 and 1/4.
    entropy = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    assert redundancy.effective_heads == pytest.approx(np.exp(entropy))
    assert head_gradient_redundancy(np.stack([a])).effective_heads == pytest.approx(1)
    np.testing.assert_allclose(head_gradient_redundancy(np.stack([a, -a])).max_similarity, -1)
    assert np.isnan(head_gradient_similarity(np.stack([a, 0 * a]))[0, 1])
    with pytest.raises(ValueError, match="non-zero gradient"):
        head_gradient_redundancy(np.stack([a, 0 * a]))


def test_split_head_parameters():
    weight = np.arange(12.0).reshape(2, 6)
    split = split_head_parameters(weight, 3)
    assert split.shape == (3, 2, 2)
    np.testing.assert_array_equal(split[1], weight[:, 2:4])
    with pytest.raises(ValueError, match="cannot split"):
        split_head_parameters(weight, 4)


def test_invalid_gradients_raise():
    with pytest.raises(ValueError, match="NaN or infinite"):
        position_norms(np.array([[np.nan]]))
    with pytest.raises(ValueError, match="at least 3 dimensions"):
        head_gradient_norms(np.ones((2, 2)))
