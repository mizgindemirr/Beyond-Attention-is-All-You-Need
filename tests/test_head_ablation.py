"""Selection and removal of heads, and measures of the effect."""

import numpy as np
import pytest

from attention import MultiHeadAttention
from attention.analysis import (
    log_softmax,
    prediction_divergence,
    remove_head_outputs,
    select_heads,
    token_losses,
)
from attention.backward import multi_head_attention_forward


def test_removal_subtracts_the_contribution_of_the_heads(rng):
    layer = MultiHeadAttention.initialize(12, 4, rng, causal=True, bias=True, dtype=np.float64)
    x = rng.standard_normal((2, 7, 12))
    result, context = multi_head_attention_forward(layer, x)
    changed = layer._merge(remove_head_outputs(context.heads, [1, 3]))
    weight = layer.output_projection.weight
    contribution = sum(context.heads[:, i] @ weight[3 * i : 3 * i + 3] for i in (1, 3))
    np.testing.assert_allclose(result.output - changed, contribution, atol=1e-14)
    assert (context.heads[:, 1] != 0).any()  # the argument is unchanged


def test_removing_no_head_and_all_heads(rng):
    heads = rng.standard_normal((3, 5, 2)).astype(np.float32)
    np.testing.assert_array_equal(remove_head_outputs(heads, []), heads)
    assert (remove_head_outputs(heads, [0, 1, 2]) == 0).all()


def test_selection_is_ordered_and_resolves_ties_by_index():
    scores = [0.3, 0.9, 0.3, 0.1]
    np.testing.assert_array_equal(select_heads(scores, 2, highest=True), [0, 1])
    np.testing.assert_array_equal(select_heads(scores, 2, highest=False), [0, 3])
    assert select_heads(scores, 0, highest=True).size == 0


def test_divergence_and_losses_match_their_definitions(rng):
    p, q = rng.standard_normal((2, 3, 6, 11))
    tokens = rng.integers(0, 11, size=(3, 6))
    probabilities = [np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True) for x in (p, q)]
    expected = np.sum(probabilities[0] * np.log(probabilities[0] / probabilities[1]), axis=-1)
    np.testing.assert_allclose(prediction_divergence(q, p), expected, rtol=1e-12)
    losses = token_losses(p, tokens)
    assert losses.shape == (3, 5)
    np.testing.assert_allclose(losses[1, 2], -np.log(probabilities[0][1, 2, tokens[1, 3]]))


def test_measures_ignore_a_constant_and_survive_large_logits(rng):
    logits = rng.standard_normal((4, 9)).astype(np.float32)
    assert (prediction_divergence(logits, logits) == 0).all()
    np.testing.assert_allclose(prediction_divergence(logits + 100, logits), 0, atol=1e-10)
    nearly = logits.astype(np.float64)[np.newaxis] + 1e-9 * rng.standard_normal((200, 4, 9))
    assert (prediction_divergence(nearly, np.broadcast_to(logits, nearly.shape)) >= 0).all()
    np.testing.assert_allclose(log_softmax([1000.0, 0.0]), [0.0, -1000.0])


def test_invalid_arguments(rng):
    heads = rng.standard_normal((3, 5, 2))
    with pytest.raises(ValueError, match="lie in"):
        remove_head_outputs(heads, [3])
    with pytest.raises(ValueError, match="lie in"):
        remove_head_outputs(heads, [-1])
    with pytest.raises(TypeError, match="integers"):
        remove_head_outputs(heads, [True, False, True])
    with pytest.raises(ValueError, match="shape"):
        remove_head_outputs(heads[0], [0])
    with pytest.raises(ValueError, match="cannot select"):
        select_heads([1.0, 2.0], 3, highest=True)
    with pytest.raises(ValueError, match="NaN"):
        select_heads([1.0, np.nan], 1, highest=True)
    with pytest.raises(ValueError, match="do not match"):
        token_losses(np.zeros((4, 9)), np.zeros(5, int))
    with pytest.raises(ValueError, match="shapes differ"):
        prediction_divergence(np.zeros((4, 9)), np.zeros((3, 9)))
    with pytest.raises(ValueError, match="NaN"):
        log_softmax([np.nan, 0.0])
