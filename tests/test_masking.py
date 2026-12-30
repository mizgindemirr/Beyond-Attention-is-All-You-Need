"""Tests for mask construction, combination and broadcasting."""

import numpy as np
import pytest

from attention import (
    causal_mask,
    combine_masks,
    expand_key_padding_mask,
    expand_query_padding_mask,
    padding_mask,
    scaled_dot_product_attention,
)


def test_causal_mask_values():
    mask = causal_mask(3)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    assert causal_mask(0).shape == (0, 0)


def test_padding_mask_values():
    np.testing.assert_array_equal(
        padding_mask([2, 0, 3]), [[1, 1, 0], [0, 0, 0], [1, 1, 1]]
    )
    assert padding_mask([2, 1], max_length=5).shape == (2, 5)
    np.testing.assert_array_equal(padding_mask(2, max_length=3), [1, 1, 0])


def test_combined_causal_and_padding_mask():
    combined = combine_masks(
        causal_mask(3), None, expand_key_padding_mask(padding_mask([3, 2]))
    )
    np.testing.assert_array_equal(
        combined,
        [
            [[1, 0, 0], [1, 1, 0], [1, 1, 1]],
            [[1, 0, 0], [1, 1, 0], [1, 1, 0]],
        ],
    )


def test_combining_nothing_means_no_restriction():
    assert combine_masks() is None
    assert combine_masks(None, None) is None


def test_combining_does_not_modify_its_arguments():
    first, second = causal_mask(3), np.zeros((3, 3), dtype=bool)
    combine_masks(first, second)
    np.testing.assert_array_equal(first, causal_mask(3))


@pytest.mark.parametrize("shape", [(), (1,), (7,), (5, 1), (1, 7), (5, 7), (2, 1, 7), (2, 5, 7)])
def test_mask_broadcasting_equals_explicit_expansion(shape):
    rng = np.random.default_rng(0)
    query, key, value = (rng.normal(size=(2, n, d)) for n, d in ((5, 4), (7, 4), (7, 3)))
    mask = np.asarray(rng.random(shape) < 0.5)
    expanded = np.array(np.broadcast_to(mask, (2, 5, 7)))
    result = scaled_dot_product_attention(query, key, value, mask)
    expected = scaled_dot_product_attention(query, key, value, expanded)
    np.testing.assert_array_equal(result.weights, expected.weights)
    np.testing.assert_array_equal(result.weights[~expanded], 0.0)


def test_expansion_disambiguates_square_batches():
    # With B == T == 2 an unexpanded (B, S) mask would be read as (T, S).
    valid = padding_mask([1, 3])
    operands = np.ones((2, 2, 4)), np.ones((2, 3, 4)), np.ones((2, 3, 1))
    weights = scaled_dot_product_attention(*operands, expand_key_padding_mask(valid)).weights
    np.testing.assert_array_equal(weights[0], [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(weights[1], 1 / 3)


@pytest.mark.parametrize("bad", [np.ones((3, 3)), np.ones((3, 3), dtype=int)])
def test_non_boolean_masks_raise(bad):
    with pytest.raises(TypeError, match="must be boolean"):
        combine_masks(bad)
    with pytest.raises(TypeError, match="must be boolean"):
        expand_key_padding_mask(bad)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="non-negative"):
        causal_mask(-1)
    with pytest.raises(TypeError):
        causal_mask(2.0)
    with pytest.raises(TypeError, match="must be integers"):
        padding_mask([1.0, 2.0])
    with pytest.raises(ValueError, match="must lie in"):
        padding_mask([4], max_length=3)
    with pytest.raises(ValueError, match="must lie in"):
        padding_mask([-1, 2])
    with pytest.raises(ValueError, match="must not be empty"):
        padding_mask(np.array([], dtype=int))
    with pytest.raises(ValueError, match="cannot be broadcast"):
        combine_masks(causal_mask(3), causal_mask(4))
    with pytest.raises(ValueError, match=r"shape \(\.\.\., S\)"):
        expand_key_padding_mask(True)
    with pytest.raises(ValueError, match=r"shape \(\.\.\., T\)"):
        expand_query_padding_mask(True)
