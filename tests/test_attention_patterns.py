"""Statistics of where attention goes."""

import numpy as np
import pytest

from attention import causal_mask, softmax
from attention.analysis import (
    attention_distance,
    attention_on_targets,
    continuation_targets,
    first_token_targets,
    local_targets,
    max_probability,
    previous_token_targets,
    repeated_token_targets,
    uniform_attention,
)

TOKENS = np.array([5, 7, 5, 7, 9, 5])


def random_weights(rng, shape):
    return softmax(rng.standard_normal(shape), mask=causal_mask(shape[-1]))


def test_previous_token_head_scores_one():
    weights = np.eye(6, k=-1)
    weights[0, 0] = 1.0
    assert attention_on_targets(weights[None], previous_token_targets(6)) == [1.0]
    np.testing.assert_allclose(attention_distance(weights[None]), [5 / 6])


def test_first_token_head_scores_one_and_its_distance_is_the_position():
    weights = np.zeros((1, 6, 6))
    weights[..., 0] = 1.0
    assert attention_on_targets(weights, first_token_targets(6)) == [1.0]
    np.testing.assert_allclose(attention_distance(weights), [2.5])
    # Only the second query has the first token among its targets.
    np.testing.assert_allclose(attention_on_targets(weights, previous_token_targets(6)), [0.2])


def test_target_sets_match_their_definitions(rng):
    tokens = rng.integers(0, 4, size=(3, 20))
    repeated, continuation = repeated_token_targets(tokens), continuation_targets(tokens)
    local = local_targets(20, 5)
    for b, t, s in np.ndindex(3, 20, 20):
        assert repeated[b, t, s] == (s < t and tokens[b, s] == tokens[b, t])
        assert continuation[b, t, s] == (0 < s < t and tokens[b, s - 1] == tokens[b, t])
        assert local[t, s] == (t >= 5 and t - 5 < s <= t)


def test_repeated_and_continuation_targets_example():
    np.testing.assert_array_equal(np.flatnonzero(repeated_token_targets(TOKENS)[5]), [0, 2])
    np.testing.assert_array_equal(np.flatnonzero(continuation_targets(TOKENS)[5]), [1, 3])


def test_matches_explicit_average_with_masks_and_batches(rng):
    weights = random_weights(rng, (2, 3, 8, 8))
    weights[0, 1, 4] = 0.0  # a query without admissible keys
    targets = rng.random((2, 8, 8)) < 0.3
    targets[:, 2] = False
    query_mask = rng.random((2, 8)) < 0.8
    actual = attention_on_targets(weights, targets, query_mask=query_mask)
    for b, h in np.ndindex(2, 3):
        used = [
            weights[b, h, t, targets[b, t]].sum()
            for t in range(8)
            if targets[b, t].any() and query_mask[b, t] and weights[b, h, t].any()
        ]
        np.testing.assert_allclose(actual[b, h], np.mean(used), rtol=1e-14)


def test_statistics_are_nan_without_any_target(rng):
    weights = random_weights(rng, (2, 5, 5))
    assert np.isnan(attention_on_targets(weights, repeated_token_targets(np.arange(5)))).all()


def test_uniform_attention_is_the_baseline():
    weights = uniform_attention(causal_mask(16))
    assert weights.shape == (1, 16, 16)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0)
    # The mean of 1 / (t + 1) over the queries 1..15.
    expected = np.mean(1 / np.arange(2, 17))
    np.testing.assert_allclose(attention_on_targets(weights, first_token_targets(16)), [expected])
    np.testing.assert_allclose(attention_distance(weights), [np.arange(16).mean() / 2])
    np.testing.assert_allclose(max_probability(weights), [np.mean(1 / np.arange(1, 17))])
    assert (uniform_attention(np.zeros((3, 3), bool)) == 0).all()


def test_max_probability_ignores_masked_queries():
    weights = np.array([[[1.0, 0.0], [0.5, 0.5]]])
    np.testing.assert_allclose(max_probability(weights), [0.75])
    np.testing.assert_allclose(max_probability(weights, query_mask=[False, True]), [0.5])


def test_invalid_arguments(rng):
    weights = random_weights(rng, (2, 5, 5))
    with pytest.raises(ValueError, match="do not match"):
        attention_on_targets(weights, previous_token_targets(4))
    with pytest.raises(TypeError, match="boolean"):
        attention_on_targets(weights, np.eye(5))
    with pytest.raises(ValueError, match="self-attention"):
        attention_distance(np.full((1, 2, 4), 0.25))
    with pytest.raises(ValueError, match="window"):
        local_targets(5, 0)
    with pytest.raises(TypeError, match="integers"):
        repeated_token_targets(np.array([1.0, 2.0]))
