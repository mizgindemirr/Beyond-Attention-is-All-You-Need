"""Tests of the backward pass of scaled dot-product attention."""

import tracemalloc

import numpy as np
import pytest

from attention import causal_mask, scaled_dot_product_attention
from attention.backward import (
    compare_gradients,
    numerical_gradient,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from attention.backward._contraction import contract
from tests.reference import reference_attention_gradients

DTYPES = [np.float16, np.float32, np.float64]


def random_problem(seed, dtype=np.float64, t=5, s=7, d_k=4, d_v=3, batch=()):
    rng = np.random.default_rng(seed)
    shapes = ((*batch, t, d_k), (*batch, s, d_k), (*batch, s, d_v), (*batch, t, d_v))
    return [rng.normal(size=shape).astype(dtype) for shape in shapes]


def test_matches_hand_computed_gradients():
    # One query, two keys with equal scores: P = (1/2, 1/2), V = (1, 3), G = 1.
    # dP = (1, 3), <P, dP> = 2, dZ = (-1/2, 1/2); d_k = 1, so s = 1.
    q, k = np.array([[2.0]]), np.array([[1.0], [1.0]])
    _, context = scaled_dot_product_attention_forward(q, k, np.array([[1.0], [3.0]]))
    g = scaled_dot_product_attention_backward(context, np.array([[1.0]]))
    np.testing.assert_allclose(g.weights, [[1, 3]])
    np.testing.assert_allclose(g.scores, [[-0.5, 0.5]])
    np.testing.assert_allclose(g.value, [[0.5], [0.5]])
    np.testing.assert_allclose(g.query, [[0.0]], atol=1e-16)  # equal keys: no direction
    np.testing.assert_allclose(g.key, [[-1.0], [1.0]])


@pytest.mark.parametrize("scale", [None, 1.0, 2.5])
@pytest.mark.parametrize("masked", [False, True])
def test_matches_loop_reference(scale, masked):
    q, k, v, upstream = random_problem(0)
    mask = np.random.default_rng(1).random((5, 7)) < 0.6 if masked else np.ones((5, 7), bool)
    mask[3] = not masked
    _, context = scaled_dot_product_attention_forward(q, k, v, mask, scale=scale)
    actual = scaled_dot_product_attention_backward(context, upstream)
    expected = reference_attention_gradients(q, k, v, mask, upstream, scale)
    for name, reference in expected.items():
        np.testing.assert_allclose(getattr(actual, name), reference, atol=1e-13)


@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_equals_function_without_context(dtype):
    q, k, v, _ = random_problem(2, dtype, batch=(2,))
    mask = np.random.default_rng(3).random((2, 5, 7)) < 0.5
    plain = scaled_dot_product_attention(q, k, v, mask, scale=0.3)
    result, context = scaled_dot_product_attention_forward(q, k, v, mask, scale=0.3)
    np.testing.assert_array_equal(result.output, plain.output)
    np.testing.assert_array_equal(result.weights, plain.weights)
    assert context.query is q and context.key is k and context.value is v
    if dtype == np.float16:  # the context keeps the weights before rounding
        assert context.weights.dtype == np.float32
        np.testing.assert_array_equal(context.weights.astype(np.float16), result.weights)
    else:
        assert context.weights is result.weights
    assert context.nbytes == q.nbytes + k.nbytes + v.nbytes + context.weights.nbytes


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_scores_and_fully_masked_rows_have_zero_gradient(dtype):
    q, k, v, upstream = random_problem(4, dtype)
    mask = np.random.default_rng(5).random((5, 7)) < 0.5
    mask[1] = False  # a query without keys
    mask[:, 2] = False  # a key without queries
    _, context = scaled_dot_product_attention_forward(q, k, v, mask)
    g = scaled_dot_product_attention_backward(context, upstream)
    assert all(a.dtype == dtype and np.isfinite(a).all() for a in g)
    assert (g.scores[~mask] == 0).all() and (g.query[1] == 0).all()
    assert (g.key[2] == 0).all() and (g.value[2] == 0).all()
    assert (g.weights[1] != 0).any()  # the weights are treated as free variables


def test_causal_gradient_does_not_reach_the_future():
    q, k, v, upstream = random_problem(6, t=6, s=6)
    upstream[3:] = 0  # the loss depends on the first three outputs only
    _, context = scaled_dot_product_attention_forward(q, k, v, causal_mask(6))
    g = scaled_dot_product_attention_backward(context, upstream)
    for array in (g.query, g.key, g.value):
        assert (array[3:] == 0).all() and (array[:3] != 0).any()


@pytest.mark.parametrize(
    "batches",
    [
        ((), (), (4,)),
        ((), (4,), (4,)),
        ((4,), (), ()),
        ((4,), (1,), (4,)),
        ((3, 1), (1, 4), (1,)),
        ((2, 3, 4), (2, 1, 4), (2, 1, 1)),
        ((2, 1, 4), (1, 3, 1), (2, 3, 4)),
    ],
)
def test_broadcast_operands_receive_summed_gradients(batches):
    rng = np.random.default_rng(7)
    shapes = ((5, 4), (7, 4), (7, 3))
    operands = [rng.normal(size=(*b, *s)) for b, s in zip(batches, shapes)]
    full = np.broadcast_shapes(*batches)
    upstream = rng.normal(size=(*full, 5, 3))
    _, context = scaled_dot_product_attention_forward(*operands)
    actual = scaled_dot_product_attention_backward(context, upstream)
    # Physical replication, then summation over the copies.
    copies = [np.broadcast_to(a, (*full, *a.shape[-2:])).copy() for a in operands]
    _, context = scaled_dot_product_attention_forward(*copies)
    expanded = scaled_dot_product_attention_backward(context, upstream)
    for name, operand in zip(("query", "key", "value"), operands):
        gradient = getattr(expanded, name)
        lead = gradient.ndim - operand.ndim
        summed = gradient.sum(axis=tuple(range(lead)))
        axes = tuple(i for i, n in enumerate(operand.shape[:-2]) if n == 1)
        summed = summed.sum(axis=axes, keepdims=True)
        assert getattr(actual, name).shape == operand.shape
        np.testing.assert_allclose(getattr(actual, name), summed, atol=1e-12)


def test_contract_matches_einsum():
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=(2, 3, 4, 5, 6)), rng.normal(size=(2, 3, 4, 5, 7))
    for shape, formula in (
        ((2, 3, 4, 6, 7), "abcni,abcnj->abcij"),
        ((2, 1, 4, 6, 7), "abcni,abcnj->acij"),
        ((4, 6, 7), "abcni,abcnj->cij"),
        ((6, 7), "abcni,abcnj->ij"),
    ):
        expected = np.einsum(formula, a, b).reshape(shape)
        np.testing.assert_allclose(contract(a, b, shape), expected, atol=1e-12)


def test_backward_is_linear_in_the_upstream_gradient():
    q, k, v, g1 = random_problem(9)
    g2 = random_problem(10)[3]
    _, context = scaled_dot_product_attention_forward(q, k, v)
    first, second, both = (
        scaled_dot_product_attention_backward(context, g) for g in (g1, g2, 2 * g1 - g2)
    )
    for a, b, c in zip(first, second, both):
        np.testing.assert_allclose(c, 2 * a - b, atol=1e-12)


def test_permuting_keys_permutes_their_gradients():
    q, k, v, upstream = random_problem(11)
    order = np.random.default_rng(12).permutation(7)
    _, context = scaled_dot_product_attention_forward(q, k, v)
    plain = scaled_dot_product_attention_backward(context, upstream)
    _, context = scaled_dot_product_attention_forward(q, k[order], v[order])
    permuted = scaled_dot_product_attention_backward(context, upstream)
    np.testing.assert_allclose(permuted.key, plain.key[order], atol=1e-13)
    np.testing.assert_allclose(permuted.value, plain.value[order], atol=1e-13)
    np.testing.assert_allclose(permuted.query, plain.query, atol=1e-13)


def test_float16_gradients_are_rounded_once_from_float32():
    q, k, v, upstream = random_problem(13, np.float16)
    _, context = scaled_dot_product_attention_forward(q, k, v)
    half = scaled_dot_product_attention_backward(context, upstream)
    _, context = scaled_dot_product_attention_forward(
        *(a.astype(np.float32) for a in (q, k, v))
    )
    single = scaled_dot_product_attention_backward(context, upstream.astype(np.float32))
    for a, b in zip(half, single):
        np.testing.assert_array_equal(a, b.astype(np.float16))


def test_float16_underflow_is_flushed_and_overflow_raises():
    q, k, v, _ = random_problem(14, np.float16)
    _, context = scaled_dot_product_attention_forward(q, k, v)
    tiny = np.full((5, 3), 6e-8, np.float16)
    gradient = scaled_dot_product_attention_backward(context, tiny)
    assert all(np.isfinite(a).all() for a in gradient)
    assert (gradient.value == 0).any()
    with pytest.raises(FloatingPointError, match="gradient of .* overflowed"):
        scaled_dot_product_attention_backward(context, np.full((5, 3), 6e4, np.float16))


def test_large_queries_do_not_overflow_the_key_gradient():
    # factor * dZ^T Q is representable although dZ^T Q is not.
    largest = float(np.finfo(np.float32).max)
    d_k = 16
    q = np.full((8, d_k), largest / 16, np.float32)
    k, v = np.zeros((2, d_k), np.float32), np.array([[1.0], [-1.0]], np.float32)
    _, context = scaled_dot_product_attention_forward(q, k, v)
    gradient = scaled_dot_product_attention_backward(context, np.full((8, 1), 6, np.float32))
    expected = 8 * 3 * (largest / 16) / 4  # dZ = 3, s = 1/4
    np.testing.assert_allclose(gradient.key[0] / expected, 1.0, rtol=1e-6)


def test_query_gradient_is_a_weighted_covariance():
    # dL/dQ_t = s Cov_{p_t}(k, v) G_t: only directions in which keys and values vary
    # together under the attention distribution contribute.
    q, k, v, upstream = random_problem(18)
    _, context = scaled_dot_product_attention_forward(q, k, v, scale=0.7)
    gradient = scaled_dot_product_attention_backward(context, upstream).query
    for t, p in enumerate(context.weights):
        covariance = (k - p @ k).T @ (p[:, np.newaxis] * (v - p @ v))
        np.testing.assert_allclose(gradient[t], 0.7 * covariance @ upstream[t], atol=1e-13)


def test_gradient_with_respect_to_scores():
    q, k, v, upstream = random_problem(15)
    from attention import dot_product_scores, softmax

    scores = dot_product_scores(q, k)
    numeric = numerical_gradient(lambda z: np.sum(upstream * (softmax(z) @ v)), scores)
    _, context = scaled_dot_product_attention_forward(q, k, v)
    g = scaled_dot_product_attention_backward(context, upstream)
    assert compare_gradients(g.scores, numeric).normalized < 1e-9


def test_peak_memory_is_two_weight_arrays():
    q, k, v, upstream = random_problem(16, np.float32, t=512, s=512, d_k=8, d_v=8, batch=(4,))
    _, context = scaled_dot_product_attention_forward(q, k, v)
    tracemalloc.start()
    try:
        scaled_dot_product_attention_backward(context, upstream)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # dP and dZ plus one temporary in the softmax derivative; no (S, S) Jacobians.
    assert peak < 3.3 * context.weights.nbytes


def test_empty_source_and_invalid_arguments():
    q, k, v, upstream = random_problem(17)
    _, context = scaled_dot_product_attention_forward(q, k[:0], v[:0])
    g = scaled_dot_product_attention_backward(context, upstream)
    assert (g.query == 0).all() and g.key.shape == (0, 4) and g.scores.shape == (5, 0)
    _, context = scaled_dot_product_attention_forward(q, k, v)
    with pytest.raises(ValueError, match="must have shape"):
        scaled_dot_product_attention_backward(context, upstream[:1])
    with pytest.raises(TypeError, match="forward dtype"):
        scaled_dot_product_attention_backward(context, upstream.astype(np.float32))
    with pytest.raises(ValueError, match="NaN or infinite"):
        scaled_dot_product_attention_backward(context, np.full_like(upstream, np.inf))
