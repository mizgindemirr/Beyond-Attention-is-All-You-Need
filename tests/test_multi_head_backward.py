"""Tests of the backward passes of the single-head and multi-head layers."""

import numpy as np
import pytest

from attention import (
    CrossAttention,
    LinearProjection,
    MultiHeadAttention,
    QKVProjection,
    SelfAttention,
    causal_mask,
    expand_query_padding_mask,
    padding_mask,
)
from attention.backward import (
    cross_attention_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
    self_attention_forward,
    single_head_attention_backward,
)

DTYPES = [np.float16, np.float32, np.float64]


def make_layer(seed=0, dtype=np.float64, **options):
    return MultiHeadAttention.initialize(
        8, 4, np.random.default_rng(seed), dtype=dtype, bias=True, **options
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_equals_layer(dtype):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 6, 8)).astype(dtype)
    source = rng.normal(size=(2, 7, 5)).astype(dtype)
    valid, source_valid = padding_mask([6, 3]), padding_mask([7, 2])
    allowed = rng.random((6, 7)) < 0.6
    single = SelfAttention.initialize(8, 4, 3, rng, causal=True, dtype=dtype)
    cross = CrossAttention.initialize(8, 5, 4, 3, rng, dtype=dtype)
    masks = {"key_padding_mask": source_valid, "attention_mask": allowed}
    for layer, forward, inputs, options in (
        (single, self_attention_forward, (x,), {"key_padding_mask": valid}),
        (cross, cross_attention_forward, (x, source), masks),
        (make_layer(causal=True, dtype=dtype), multi_head_attention_forward, (x,), {}),
        (
            make_layer(d_source=5, dtype=dtype),
            multi_head_attention_forward,
            (x, source),
            masks,
        ),
    ):
        plain = layer(*inputs, **options)
        result, context = forward(layer, *inputs, **options)
        np.testing.assert_array_equal(result.output, plain.output)
        np.testing.assert_array_equal(result.weights, plain.weights)
        assert context.dtype == dtype


def test_one_head_with_identity_output_equals_single_head():
    rng = np.random.default_rng(2)
    single = SelfAttention.initialize(8, 4, 5, rng, causal=True, bias=True, dtype=np.float64)
    multi = MultiHeadAttention(single.projection, LinearProjection(np.eye(5)), 1, causal=True)
    x, g = rng.normal(size=(2, 6, 8)), rng.normal(size=(2, 6, 5))
    a = single_head_attention_backward(self_attention_forward(single, x)[1], g)
    b = multi_head_attention_backward(multi_head_attention_forward(multi, x)[1], g)
    np.testing.assert_allclose(a.input, b.input, atol=1e-14)
    for name in ("query", "key", "value"):
        for left, right in zip(getattr(a, name), getattr(b, name)):
            np.testing.assert_allclose(left, right, atol=1e-14)
    assert a.output is None
    np.testing.assert_allclose(a.heads, b.heads[:, 0], atol=1e-15)


def test_heads_match_independent_single_head_layers():
    layer = make_layer(3, causal=True)
    rng = np.random.default_rng(4)
    x, g = rng.normal(size=(2, 6, 8)), rng.normal(size=(2, 6, 8))
    gradients = multi_head_attention_backward(multi_head_attention_forward(layer, x)[1], g)
    upstream = g @ layer.output_projection.weight.T
    total = np.zeros_like(x)
    for i in range(4):
        part = slice(2 * i, 2 * i + 2)
        head = SelfAttention(
            QKVProjection(
                *(
                    LinearProjection(p.weight[:, part], p.bias[part])
                    for p in (
                        layer.projection.query,
                        layer.projection.key,
                        layer.projection.value,
                    )
                )
            ),
            causal=True,
        )
        _, context = self_attention_forward(head, x)
        single = single_head_attention_backward(context, upstream[..., part])
        total += single.input
        for name in ("query", "key", "value"):
            np.testing.assert_allclose(
                getattr(gradients, name).weight[:, part], getattr(single, name).weight, atol=1e-13
            )
        for name in ("query", "key", "value", "scores", "weights"):
            np.testing.assert_allclose(
                getattr(gradients.attention, name)[:, i],
                getattr(single.attention, name),
                atol=1e-13,
            )
        np.testing.assert_allclose(gradients.heads[:, i], single.heads, atol=1e-14)
    np.testing.assert_allclose(gradients.input, total, atol=1e-13)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_shapes_and_dtypes(dtype):
    layer = make_layer(5, dtype=dtype, d_source=5, d_k=3, d_v=6)
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2, 6, 8)).astype(dtype)
    source = rng.normal(size=(2, 7, 5)).astype(dtype)
    result, context = multi_head_attention_forward(layer, x, source)
    g = multi_head_attention_backward(context, result.output)
    shapes = {
        "query": (8, 12),
        "key": (5, 12),
        "value": (5, 24),
        "output": (24, 8),
    }
    for name, shape in shapes.items():
        weight, bias = getattr(g, name)
        assert weight.shape == shape and bias.shape == shape[1:]
        assert weight.dtype == bias.dtype == dtype
    assert g.input.shape == x.shape and g.source.shape == source.shape
    a = g.attention
    assert a.query.shape == (2, 4, 6, 3) and a.key.shape == (2, 4, 7, 3)
    assert a.value.shape == (2, 4, 7, 6) and a.scores.shape == (2, 4, 6, 7)
    assert g.heads.shape == (2, 4, 6, 6)
    assert {array.dtype for array in (g.input, g.source, g.heads, *a)} == {np.dtype(dtype)}


def test_batched_parameter_gradients_are_sums_over_examples():
    layer = make_layer(7, causal=True)
    rng = np.random.default_rng(8)
    x, g = rng.normal(size=(3, 6, 8)), rng.normal(size=(3, 6, 8))
    valid = padding_mask([6, 4, 1])
    joint = multi_head_attention_backward(
        multi_head_attention_forward(layer, x, key_padding_mask=valid)[1], g
    )
    singles = [
        multi_head_attention_backward(
            multi_head_attention_forward(layer, x[b], key_padding_mask=valid[b])[1], g[b]
        )
        for b in range(3)
    ]
    np.testing.assert_allclose(joint.input, [s.input for s in singles], atol=1e-13)
    for name in ("query", "key", "value", "output"):
        for i in (0, 1):
            total = sum(getattr(s, name)[i] for s in singles)
            np.testing.assert_allclose(getattr(joint, name)[i], total, atol=1e-13)


def test_unbatched_query_with_batched_source():
    layer = make_layer(9, d_source=5)
    rng = np.random.default_rng(10)
    x, source, g = (rng.normal(size=s) for s in ((6, 8), (3, 7, 5), (3, 6, 8)))
    result = multi_head_attention_backward(multi_head_attention_forward(layer, x, source)[1], g)
    repeated = np.broadcast_to(x, (3, 6, 8)).copy()
    full = multi_head_attention_backward(
        multi_head_attention_forward(layer, repeated, source)[1], g
    )
    np.testing.assert_allclose(result.input, full.input.sum(axis=0), atol=1e-13)
    np.testing.assert_allclose(result.source, full.source, atol=1e-13)
    np.testing.assert_allclose(result.query.weight, full.query.weight, atol=1e-13)


def test_masks_block_gradients():
    layer = make_layer(11, causal=True)
    rng = np.random.default_rng(12)
    x, g = rng.normal(size=(2, 6, 8)), rng.normal(size=(2, 6, 8))
    valid = padding_mask([6, 3])
    _, context = multi_head_attention_forward(
        layer, x, key_padding_mask=valid, attention_mask=expand_query_padding_mask(valid)
    )
    gradients = multi_head_attention_backward(context, g)
    allowed = causal_mask(6) & valid[:, None, :] & valid[:, :, None]
    blocked = np.broadcast_to(~allowed[:, None], gradients.attention.scores.shape)
    assert (gradients.attention.scores[blocked] == 0).all()
    assert (gradients.input[1, 3:] == 0).all()  # padding neither attends nor is attended
    assert (gradients.input[1, :3] != 0).any()
    # The output bias is added to every row, including those of fully masked queries.
    np.testing.assert_allclose(gradients.output.bias, g.sum(axis=(0, 1)), atol=1e-13)


@pytest.mark.parametrize("dtype", DTYPES)
def test_key_bias_gradient_is_zero_up_to_rounding(dtype):
    # A key bias shifts all scores of a query equally, which softmax ignores.
    layer = make_layer(13, dtype=dtype)
    rng = np.random.default_rng(14)
    x, g = rng.normal(size=(2, 2, 6, 8)).astype(dtype)
    gradients = multi_head_attention_backward(multi_head_attention_forward(layer, x)[1], g)
    assert np.abs(gradients.key.bias).max() < 32 * np.finfo(np.result_type(dtype, "f4")).eps
    assert np.abs(gradients.query.bias).max() > 1e-3


def test_context_memory_and_misuse():
    layer = make_layer(15)
    x = np.random.default_rng(16).normal(size=(2, 6, 8))
    result, context = multi_head_attention_forward(layer, x)
    q = k = v = heads = 2 * 6 * 8 * 8
    assert context.nbytes == q + k + v + heads + result.weights.nbytes
    with pytest.raises(ValueError, match="with an output projection"):
        single_head_attention_backward(context, result.output)
    with pytest.raises(ValueError, match="must have shape"):
        multi_head_attention_backward(context, result.output[:1])
    single = SelfAttention.initialize(8, 4, 3, np.random.default_rng(17), dtype=np.float64)
    result, context = self_attention_forward(single, x)
    with pytest.raises(ValueError, match="without an output projection"):
        multi_head_attention_backward(context, result.output)
