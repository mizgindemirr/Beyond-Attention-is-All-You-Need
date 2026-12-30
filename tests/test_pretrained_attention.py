"""Real pretrained weights; run with ``python -m pytest -m pretrained``.

The models are read from the local cache and never downloaded. A missing model skips its tests.
``python -m experiments.pretrained_common --download`` fetches the pinned revisions.
"""

import numpy as np
import pytest

from attention.analysis.pretrained import (
    MODELS,
    AttentionTrace,
    adapt_attention,
    attention_modules,
    load_model,
    record_attention,
    trace_arrays,
    trace_gradients,
)

pytestmark = [
    pytest.mark.pretrained,
    # The libraries may warn while loading a model; numerical warnings of NumPy still fail.
    pytest.mark.filterwarnings("default::FutureWarning", "default::DeprecationWarning"),
]

TEXT = "The capital of France is Paris. The capital of Italy is"


@pytest.fixture(scope="module", params=list(MODELS))
def recorded(request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    try:
        model, tokenizer = load_model(MODELS[request.param], local_files_only=True)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")
    ids = torch.tensor([tokenizer.encode(TEXT)])
    with record_attention(model) as traces:
        model(ids, labels=ids, use_cache=False).loss.backward()
    return request.param, model, tokenizer, ids, traces


def relative(actual, expected):
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def layer_indices(model):
    count = len(attention_modules(model))
    return 0, count // 2, count - 1


def test_layout_of_the_heads(recorded):
    name, model, *_ = recorded
    expected = {"gpt2": (12, 12), "smollm2-135m": (9, 3), "qwen2.5-0.5b": (14, 2)}
    layer = adapt_attention(model, 0)
    assert (layer.num_heads, layer.num_kv_heads) == expected[name]


def test_model_predicts_the_expected_token(recorded):
    # Detects wrongly loaded weights, which the layer comparisons cannot.
    _, model, tokenizer, ids, _ = recorded
    assert tokenizer.decode(model(ids).logits[0, -1].argmax()) == " Rome"


def test_every_stage_matches_the_reference(recorded):
    _, model, _, _, traces = recorded
    for index in layer_indices(model):
        reference = trace_arrays(traces[index])
        layer = adapt_attention(model, index)
        trace, _ = layer.forward(reference.inputs)
        for field in AttentionTrace._fields[1:]:
            actual, expected = getattr(trace, field), getattr(reference, field)
            if field == "scores":
                causal = np.tri(expected.shape[-1], dtype=bool)
                actual, expected = actual[..., causal], expected[..., causal]
            assert relative(actual, expected) < 2e-5, (index, field)
        core = layer.attend(reference.encoded_query, reference.encoded_key, reference.value)
        assert relative(core.output, reference.heads) < 2e-5


def test_gradients_of_the_loss_match_autograd(recorded):
    _, model, _, _, traces = recorded
    for index in layer_indices(model):
        gradient = trace_gradients(traces[index])
        layer = adapt_attention(model, index)
        _, context = layer.forward(trace_arrays(traces[index]).inputs)
        manual = layer.backward(context, gradient.output)
        assert relative(manual.input, gradient.inputs) < 5e-5
        assert relative(manual.attention.key, gradient.encoded_key) < 5e-5
        assert relative(manual.attention.value, gradient.value) < 5e-5


def test_token_by_token_evaluation_matches_the_reference(recorded):
    _, model, _, _, traces = recorded
    for index in layer_indices(model):
        reference = trace_arrays(traces[index])
        cached = adapt_attention(model, index).cached()
        cache = cached.new_cache(1, capacity=reference.inputs.shape[1])
        steps = [
            cached.decode(reference.inputs[:, t : t + 1], cache).output
            for t in range(reference.inputs.shape[1])
        ]
        assert relative(np.concatenate(steps, axis=1), reference.output) < 2e-5
        assert relative(cache.keys, reference.encoded_key) < 2e-5
