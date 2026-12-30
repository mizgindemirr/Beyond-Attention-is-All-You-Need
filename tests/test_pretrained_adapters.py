"""Rotary encoding and adapters, without any download.

The adapters are checked against the reference implementation with small randomly initialised
models of the supported types. These tests need PyTorch and Transformers and are skipped otherwise.
"""

import numpy as np
import pytest

from attention import GroupedQueryAttention, MultiHeadAttention
from attention._heads import merge_heads
from attention.analysis.pretrained import (
    MODELS,
    AttentionTrace,
    PretrainedAttention,
    adapt_attention,
    apply_rotary,
    attention_modules,
    heads_removed,
    record_attention,
    rotary_embedding,
    trace_arrays,
    trace_gradients,
)
from attention.backward import compare_gradients, numerical_gradient

THETA = 10_000.0
KINDS = ("gpt2", "llama", "qwen2")


def rotary_layer(rng, dtype=np.float64, bias=True):
    layer = GroupedQueryAttention.initialize(16, 4, 2, rng, causal=True, bias=bias, dtype=dtype)
    return PretrainedAttention(layer, THETA)


# NumPy only


def test_rotation_matches_the_complex_definition(rng):
    x = rng.standard_normal((2, 5, 8))
    cosine, sine = rotary_embedding(5, 8, THETA, start_position=3, dtype=np.float64)
    rotated = apply_rotary(x, cosine, sine)
    frequency = THETA ** (-np.arange(0, 8, 2) / 8)
    phase = np.exp(1j * np.arange(3, 8)[:, None] * frequency)
    expected = (x[..., :4] + 1j * x[..., 4:]) * phase
    np.testing.assert_allclose(rotated[..., :4], expected.real, atol=1e-14)
    np.testing.assert_allclose(rotated[..., 4:], expected.imag, atol=1e-14)
    np.testing.assert_allclose(apply_rotary(rotated, cosine, sine, inverse=True), x, atol=1e-14)


def test_scores_depend_on_relative_positions_only(rng):
    q, k = rng.standard_normal((2, 1, 8))

    def score(t, s):
        a = apply_rotary(q, *rotary_embedding(1, 8, THETA, start_position=t, dtype=np.float64))
        b = apply_rotary(k, *rotary_embedding(1, 8, THETA, start_position=s, dtype=np.float64))
        return (a @ b.T).item()

    assert score(9, 4) == pytest.approx(score(105, 100), abs=1e-12)
    assert score(9, 4) != pytest.approx(score(9, 5), abs=1e-3)


def test_rotation_keeps_the_dtype_and_rejects_odd_dimensions(rng):
    angles = rotary_embedding(3, 4, THETA)
    for dtype in (np.float16, np.float32, np.float64):
        x = rng.standard_normal((3, 4)).astype(dtype)
        assert apply_rotary(x, *angles).dtype == dtype
    with pytest.raises(ValueError, match="even"):
        rotary_embedding(3, 5, THETA)


def test_layer_without_rotation_equals_the_ordinary_layer(rng):
    layer = MultiHeadAttention.initialize(12, 3, rng, causal=True, bias=True)
    x = rng.standard_normal((2, 6, 12)).astype(np.float32)
    trace, _ = PretrainedAttention(layer).forward(x)
    expected = layer(x)
    np.testing.assert_array_equal(trace.output, expected.output)
    np.testing.assert_array_equal(trace.weights, expected.weights)


def test_shift_of_all_positions_changes_nothing(rng):
    layer = rotary_layer(rng)
    x = rng.standard_normal((1, 7, 16))
    first, _ = layer.forward(x)
    shifted, _ = layer.forward(x, start_position=50)
    np.testing.assert_allclose(shifted.output, first.output, atol=1e-5)  # float32 angles
    assert np.abs(shifted.encoded_key - first.encoded_key).max() > 0.1


@pytest.mark.parametrize("blocks", [(), (3, 2)])
@pytest.mark.parametrize("sizes", [(1,) * 9, (4, 1, 4), (9,)])
def test_cached_evaluation_uses_absolute_positions(rng, blocks, sizes):
    layer = rotary_layer(rng)
    x = rng.standard_normal((2, 9, 16))
    valid = np.ones((2, 9), bool)
    valid[1, 7:] = False
    cached = layer.cached(*blocks)
    cache = cached.new_cache(2, capacity=2, growth_factor=2.0, start_position=11)
    outputs, start = [], 0
    for size in sizes:
        part = slice(start, start + size)
        outputs.append(cached.decode(x[:, part], cache, key_padding_mask=valid[:, part]).output)
        start += size
    expected, _ = layer.forward(x, key_padding_mask=valid, start_position=11)
    np.testing.assert_allclose(np.concatenate(outputs, axis=1), expected.output, atol=1e-13)
    np.testing.assert_allclose(cache.keys, expected.encoded_key, atol=1e-14)


def test_blockwise_core_equals_dense_core(rng):
    layer = rotary_layer(rng)
    x = rng.standard_normal((2, 9, 16))
    valid = np.arange(9) < np.array([[9], [6]])
    trace, _ = layer.forward(x, key_padding_mask=valid)
    operands = trace.encoded_query, trace.encoded_key, trace.value
    dense = layer.attend(*operands, key_padding_mask=valid)
    np.testing.assert_array_equal(dense.output, trace.heads)
    blockwise = layer.attend_blockwise(
        *operands,
        key_padding_mask=valid,
        query_block_size=4,
        key_block_size=2,
        return_weights=True,
    )
    np.testing.assert_allclose(blockwise.output, trace.heads, atol=1e-14)
    np.testing.assert_allclose(blockwise.weights, trace.weights, atol=1e-14)


def test_backward_pass_through_the_rotation_matches_finite_differences(rng):
    layer = rotary_layer(rng)
    x = rng.standard_normal((1, 5, 16))
    upstream = rng.standard_normal(x.shape)
    _, context = layer.forward(x, start_position=4)
    gradients = layer.backward(context, upstream, start_position=4)

    def loss(value):
        return np.sum(upstream * layer.forward(value, start_position=4)[0].output)

    assert compare_gradients(gradients.input, numerical_gradient(loss, x)).normalized < 1e-9

    def key_loss(weight):
        inner = layer.layer
        key = type(inner.key)(weight, inner.key.bias)
        changed = GroupedQueryAttention(
            inner.query, key, inner.value, inner.output, 4, 2, causal=True
        )
        trace, _ = PretrainedAttention(changed, THETA).forward(x, start_position=4)
        return np.sum(upstream * trace.output)

    numerical = numerical_gradient(key_loss, layer.layer.key.weight.copy())
    assert compare_gradients(gradients.key.weight, numerical).normalized < 1e-9


def test_only_causal_layers_are_accepted(rng):
    with pytest.raises(ValueError, match="causal"):
        PretrainedAttention(MultiHeadAttention.initialize(8, 2, rng))


def test_model_revisions_are_pinned():
    assert len(MODELS) >= 2
    for card in MODELS.values():
        assert len(card.revision) == 40 and int(card.revision, 16)


# Reference implementation with random weights


def tiny_model(kind, **options):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    if kind == "gpt2":
        config = transformers.GPT2Config(
            vocab_size=50, n_embd=24, n_layer=2, n_head=3, n_positions=64, **options
        )
        model = transformers.GPT2LMHeadModel
    else:
        shared = {
            "vocab_size": 50,
            "hidden_size": 24,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
        }
        name = "Llama" if kind == "llama" else "Qwen2"
        config = getattr(transformers, f"{name}Config")(**(shared | options))
        model = getattr(transformers, f"{name}ForCausalLM")
    config._attn_implementation = "eager"
    model = model(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("bias"):  # initialised with zeros
                parameter.normal_()
            else:  # sharper attention than that of the initialisation
                parameter.mul_(4)
    return model


def recorded(model, tokens, valid=None, backward=False):
    import torch

    with record_attention(model) as traces:
        mask = None if valid is None else torch.from_numpy(valid).long()
        ids = torch.from_numpy(tokens)
        logits = model(ids, attention_mask=mask, use_cache=False).logits
        if backward:
            logits.square().sum().backward()
    return traces


def assert_close(actual, expected, factor=100):
    scale = np.abs(expected).max()
    tolerance = factor * np.finfo(np.float32).eps * scale
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("padded", [False, True])
def test_every_stage_matches_the_reference(kind, padded, rng):
    model = tiny_model(kind)
    tokens = rng.integers(0, 50, size=(2, 11))
    valid = np.ones((2, 11), bool)
    valid[1, 8:] = not padded
    traces = recorded(model, tokens, valid if padded else None)
    assert sorted(traces) == [0, 1]
    for index, trace in traces.items():
        reference = trace_arrays(trace)
        layer = adapt_attention(model, index)
        actual, _ = layer.forward(reference.inputs, key_padding_mask=valid)
        for field in AttentionTrace._fields:
            assert getattr(actual, field).shape == getattr(reference, field).shape, field
            assert_close(getattr(actual, field), getattr(reference, field))
        core = layer.attend(
            reference.encoded_query,
            reference.encoded_key,
            reference.value,
            key_padding_mask=valid,
        )
        assert_close(core.output, reference.heads)


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_of_the_loss_match_autograd(kind, rng):
    model = tiny_model(kind)
    traces = recorded(model, rng.integers(0, 50, size=(2, 9)), backward=True)
    for index, module in enumerate(attention_modules(model)):
        expected = trace_gradients(traces[index])
        assert expected.query is None and expected.scores is None
        layer = adapt_attention(model, index)
        _, context = layer.forward(trace_arrays(traces[index]).inputs)
        gradients = layer.backward(context, expected.output)
        assert_close(gradients.input, expected.inputs, 1000)
        assert_close(gradients.heads, expected.heads, 1000)
        for name, field in (
            ("query", "encoded_query"),
            ("key", "encoded_key"),
            ("value", "value"),
            ("weights", "weights"),
        ):
            assert_close(getattr(gradients.attention, name), getattr(expected, field), 1000)
        if kind == "gpt2":
            fused = np.concatenate(
                [getattr(gradients, n).weight for n in ("query", "key", "value")], axis=1
            )
            assert_close(fused, module.c_attn.weight.grad.numpy(), 1000)
        else:
            for name in ("query", "key", "value"):
                linear = getattr(module, f"{name[0]}_proj")
                assert_close(getattr(gradients, name).weight, linear.weight.grad.numpy().T, 1000)


@pytest.mark.parametrize("kind", KINDS)
def test_cached_keys_match_the_cache_of_the_reference(kind, rng):
    model = tiny_model(kind)
    import torch
    from transformers import DynamicCache

    tokens = rng.integers(0, 50, size=(1, 8))
    reference = DynamicCache(config=model.config)
    outputs = {0: [], 1: []}
    inputs = {0: [], 1: []}
    with torch.no_grad(), record_attention(model) as traces:
        for part in (slice(0, 5), slice(5, 6), slice(6, 8)):
            model(torch.from_numpy(tokens[:, part]), cache=reference)
            for index, trace in traces.items():
                outputs[index].append(trace.output.numpy())
                inputs[index].append(trace.inputs.numpy())
    for index in (0, 1):
        cached = adapt_attention(model, index).cached()
        cache = cached.new_cache(1, capacity=8)
        for x, expected in zip(inputs[index], outputs[index]):
            assert_close(cached.decode(x, cache).output, expected)
        assert_close(cache.keys, reference.layers[index].keys.numpy())
        assert_close(cache.values, reference.layers[index].values.numpy())


@pytest.mark.parametrize("kind", KINDS)
def test_head_removal_in_the_reference_matches_removal_in_the_layer(kind, rng):
    model = tiny_model(kind)
    import torch

    ids = torch.from_numpy(rng.integers(0, 50, size=(1, 7)))
    with torch.no_grad(), record_attention(model) as traces:
        full = model(ids, use_cache=False).logits
        untouched = trace_arrays(traces[1])
        with heads_removed(model, {1: [0, 2]}):
            changed = model(ids, use_cache=False).logits
        removed = trace_arrays(traces[1])
        restored = model(ids, use_cache=False).logits
    assert not torch.equal(full, changed) and torch.equal(full, restored)
    np.testing.assert_array_equal(removed.inputs, untouched.inputs)
    expected = untouched.heads.copy()
    expected[:, [0, 2]] = 0
    layer = adapt_attention(model, 1)
    assert_close(removed.output, layer.projections[3](merge_heads(expected)))


def test_recording_restores_the_model(rng):
    model = tiny_model("llama")
    import sys

    library = sys.modules[type(attention_modules(model)[0]).__module__]
    before = library.eager_attention_forward
    with pytest.raises(RuntimeError, match="stop"), record_attention(model, [0]):
        assert library.eager_attention_forward is not before
        raise RuntimeError("stop")
    assert library.eager_attention_forward is before
    assert not attention_modules(model)[0].o_proj._forward_hooks


@pytest.mark.parametrize(
    ("kind", "options", "message"),
    [
        ("gpt2", {"scale_attn_by_inverse_layer_idx": True}, "score scale"),
        ("gpt2", {"scale_attn_weights": False}, "score scale"),
        ("gpt2", {"reorder_and_upcast_attn": True}, "reordered"),
        (
            "llama",
            {"rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}},
            "rotary",
        ),
        (
            "qwen2",
            {"use_sliding_window": True, "sliding_window": 4, "max_window_layers": 0},
            "sliding window",
        ),
    ],
)
def test_unsupported_variants_are_rejected(kind, options, message):
    model = tiny_model(kind, **options)
    with pytest.raises(ValueError, match=message):
        adapt_attention(model, 1)


def test_other_model_types_and_attention_functions_are_rejected():
    model = tiny_model("llama")
    model.config._attn_implementation = "sdpa"
    with pytest.raises(ValueError, match="eager"), record_attention(model):
        pass
    model.config.model_type = "other"
    with pytest.raises(ValueError, match="unsupported model type"):
        attention_modules(model)
