"""Tests for the attention analysis functions against closed-form values."""

import numpy as np
import pytest

from attention import (
    MultiHeadAttention,
    SlidingWindowAttention,
    causal_mask,
    padding_mask,
    softmax,
)
from attention.analysis import (
    effective_rank,
    head_cosine_similarity,
    head_divergence,
    head_entropy,
    head_redundancy,
    normalized_head_entropy,
    row_entropy,
    stable_rank,
)


def random_weights(shape=(2, 4, 6, 9), dtype=np.float64, seed=0, spread=2.0):
    logits = spread * np.random.default_rng(seed).normal(size=shape)
    return softmax(logits.astype(dtype))


def uniform_causal(length):
    mask = causal_mask(length)
    return mask / mask.sum(axis=-1, keepdims=True)


def test_entropy_of_known_distributions():
    weights = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0.25] * 4, [0.0] * 4])
    np.testing.assert_allclose(
        row_entropy(weights), [0, np.log(2), np.log(4), np.nan], rtol=1e-15
    )
    # The empty row is ignored: (0 + ln 2 + ln 4) / 3 = ln 2.
    np.testing.assert_allclose(head_entropy(weights[None]), [np.log(2)], rtol=1e-15)
    np.testing.assert_allclose(
        normalized_head_entropy(weights[None]), [(0 + 0.5 + 1) / 3], rtol=1e-15
    )
    np.testing.assert_allclose(
        head_entropy(weights[None], query_mask=np.array([1, 0, 1, 1], dtype=bool)),
        [np.log(4) / 2],
        rtol=1e-15,
    )


def test_normalised_entropy_counts_admissible_keys():
    # Uniform causal attention is maximally spread over the allowed keys. Row 0 has a
    # single admissible key and contributes zero by definition.
    weights = uniform_causal(5)[None]
    np.testing.assert_allclose(
        normalized_head_entropy(weights, mask=causal_mask(5)), [4 / 5], rtol=1e-14
    )
    assert normalized_head_entropy(weights)[0] < 0.6
    with pytest.raises(ValueError, match="excluded by mask"):
        normalized_head_entropy(np.full((1, 5, 5), 0.2), mask=causal_mask(5))


def test_cosine_similarity_of_known_heads():
    identity, uniform = np.eye(4), np.full((4, 4), 0.25)
    shifted = np.roll(identity, 1, axis=1)
    similarity = head_cosine_similarity(np.stack([identity, identity, shifted, uniform]))
    # <I, U> / (|I| |U|) = 1 / (2 * 1) = 0.5.
    expected = [[1, 1, 0, 0.5], [1, 1, 0, 0.5], [0, 0, 1, 0.5], [0.5, 0.5, 0.5, 1]]
    np.testing.assert_allclose(similarity, expected, atol=1e-15)


def test_divergence_of_known_heads():
    # Disjoint supports: ln 2. One-hot against uniform over two keys: the mixture is
    # (3/4, 1/4), so JSD = H(3/4, 1/4) - ln(2) / 2.
    a, b, c = [[1.0, 0.0]], [[0.0, 1.0]], [[0.5, 0.5]]
    mixture = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25)) - 0.5 * np.log(2)
    np.testing.assert_allclose(
        head_divergence(np.array([a, b, c])),
        [[0, np.log(2), mixture], [np.log(2), 0, mixture], [mixture, mixture, 0]],
        atol=1e-15,
    )


def test_divergence_matches_the_kullback_leibler_definition():
    weights = random_weights((3, 6, 9))
    result = head_divergence(weights)
    for i in range(3):
        for j in range(3):
            p, q = weights[i], weights[j]
            m = (p + q) / 2
            kl = (p * np.log(p / m)).sum(-1) / 2 + (q * np.log(q / m)).sum(-1) / 2
            np.testing.assert_allclose(result[i, j], kl.mean(), atol=1e-14)
    assert (result >= 0).all() and (result <= np.log(2)).all()


def test_redundancy_of_known_heads():
    identity = np.eye(4)
    shifts = np.stack([np.roll(identity, i, axis=1) for i in range(4)])
    orthogonal = head_redundancy(shifts)
    np.testing.assert_allclose(orthogonal.effective_heads, 4.0, rtol=1e-13)
    np.testing.assert_allclose(orthogonal.mean_similarity, 0.0, atol=1e-15)
    equal = head_redundancy(np.stack([identity] * 4))
    np.testing.assert_allclose(equal.effective_heads, 1.0, rtol=1e-12)
    np.testing.assert_allclose(equal.mean_similarity, 1.0, rtol=1e-14)
    # Two pairs of equal heads: similarity to the others is (1 + 0 + 0) / 3.
    pairs = head_redundancy(shifts[[0, 0, 1, 1]])
    np.testing.assert_allclose(pairs.effective_heads, 2.0, rtol=1e-12)
    np.testing.assert_allclose(pairs.mean_similarity, 1 / 3, rtol=1e-14)
    np.testing.assert_allclose(pairs.max_similarity, 1.0, rtol=1e-14)


def test_redundancy_of_a_single_head():
    result = head_redundancy(random_weights((1, 6, 9)))
    assert np.isnan(result.mean_similarity).all() and np.isnan(result.max_similarity).all()
    np.testing.assert_allclose(result.effective_heads, 1.0, rtol=1e-14)


def test_rank_of_known_matrices():
    identity, uniform = np.eye(5), np.full((5, 5), 0.2)
    zero = np.zeros((5, 5))
    np.testing.assert_allclose(
        effective_rank(np.stack([identity, uniform, zero])), [5, 1, 0], rtol=1e-12
    )
    np.testing.assert_allclose(
        stable_rank(np.stack([identity, uniform, zero])), [5, 1, 0], rtol=1e-12
    )
    # Rows e1, e1, e1, e1, e2: A^T A = diag(4, 1), singular values 2 and 1.
    # q = (2/3, 1/3); effective rank 3 / 2^(2/3); stable rank 5 / 4.
    weights = identity[[0, 0, 0, 0, 1]]
    np.testing.assert_allclose(effective_rank(weights), 3 / 2 ** (2 / 3), rtol=1e-13)
    np.testing.assert_allclose(stable_rank(weights), 1.25, rtol=1e-13)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_low_precision_weights_are_accepted(dtype):
    low, high = (random_weights(dtype=d, shape=(4, 8, 512)) for d in (dtype, np.float64))
    tolerance = 20 * np.finfo(dtype).eps
    np.testing.assert_allclose(head_entropy(low), head_entropy(high), rtol=tolerance)
    np.testing.assert_allclose(head_divergence(low), head_divergence(high), atol=tolerance)
    np.testing.assert_allclose(effective_rank(low), effective_rank(high), rtol=tolerance)


@pytest.mark.parametrize("num_heads", [1, 2, 8])
@pytest.mark.parametrize("length", [1, 7])
@pytest.mark.parametrize("causal", [True, False])
def test_functions_accept_layer_output(num_heads, length, causal):
    rng = np.random.default_rng(1)
    layer = MultiHeadAttention.initialize(16, num_heads, rng, causal=causal)
    x = rng.normal(size=(2, length, 16)).astype(np.float32)
    valid = padding_mask([length, 1], max_length=length)
    weights = layer(x, key_padding_mask=valid).weights
    mask = valid[:, None, :] & (causal_mask(length) if causal else True)
    entropy = normalized_head_entropy(weights, mask=mask, query_mask=valid)
    assert entropy.shape == (2, num_heads)
    assert ((entropy >= 0) & (entropy <= 1 + 1e-12)).all()
    assert head_entropy(weights, query_mask=valid).shape == (2, num_heads)
    similarity = head_cosine_similarity(weights, query_mask=valid)
    assert similarity.shape == (2, num_heads, num_heads)
    np.testing.assert_allclose(np.einsum("bii->bi", similarity), 1.0, rtol=1e-12)
    assert head_divergence(weights).shape == (2, num_heads, num_heads)
    effective = head_redundancy(weights).effective_heads
    assert ((effective >= 1 - 1e-9) & (effective <= num_heads + 1e-9)).all()
    rank = effective_rank(weights)
    assert rank.shape == (2, num_heads)
    assert ((rank >= 1 - 1e-9) & (rank <= length + 1e-9)).all()


def test_query_mask_equals_removing_the_rows():
    weights = random_weights((4, 6, 9))
    keep = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
    for function in (head_entropy, head_cosine_similarity, head_divergence):
        np.testing.assert_allclose(
            function(weights, query_mask=keep), function(weights[:, keep]), rtol=1e-12
        )
    for masked, removed in zip(
        head_redundancy(weights, query_mask=keep), head_redundancy(weights[:, keep])
    ):
        np.testing.assert_allclose(masked, removed, rtol=1e-12)


def test_rounding_of_low_precision_weights_is_normalised_away():
    # Three float16 thirds sum to 0.99976, but the distribution is exactly uniform.
    weights = np.full((1, 1, 3), 1 / 3, dtype=np.float16)
    assert weights.sum(dtype=np.float64) != 1.0
    np.testing.assert_allclose(normalized_head_entropy(weights), [1.0], rtol=1e-14)


def test_banded_weights_have_the_entropy_of_the_dense_weights():
    rng = np.random.default_rng(2)
    attention = MultiHeadAttention.initialize(16, 4, rng, causal=True, dtype=np.float64)
    x = rng.normal(size=(11, 16))
    local, dense = (
        SlidingWindowAttention(attention, 4, local=f)(x).weights for f in (True, False)
    )
    np.testing.assert_allclose(head_entropy(local), head_entropy(dense), rtol=1e-12)
    np.testing.assert_allclose(
        head_cosine_similarity(local), head_cosine_similarity(dense), rtol=1e-12
    )


def test_heads_without_valid_queries():
    weights = np.zeros((2, 3, 3))
    assert np.isnan(head_entropy(weights)).all()
    assert np.isnan(head_cosine_similarity(weights)).all()
    assert np.isnan(head_divergence(weights)).all()
    np.testing.assert_array_equal(effective_rank(weights), 0.0)
    with pytest.raises(ValueError, match="at least one query"):
        head_redundancy(weights)


def test_invalid_weights_raise():
    good = random_weights((2, 3, 4))
    for bad in (good * 0.5, -good, np.where(good > 0.5, np.nan, good) * np.nan):
        with pytest.raises(ValueError):
            head_entropy(bad)
    with pytest.raises(ValueError, match=r"shape \(\.\.\., h, T, S\)"):
        head_entropy(good[0])
    with pytest.raises(ValueError, match="query_mask of shape"):
        head_entropy(good, query_mask=np.ones(4, dtype=bool))
    with pytest.raises(TypeError, match="must be boolean"):
        head_entropy(good, query_mask=np.ones(3))
