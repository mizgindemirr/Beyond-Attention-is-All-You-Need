r"""Gradients of attention layers with pretrained weights and real activations.

Validation (``pretrained_gradient_validation.csv``)
---------------------------------------------------
The manual backward pass is compared with PyTorch autograd for every layer.

core    queries, keys (encoded) and values are those of the reference, and so is the gradient of the
        head outputs. ``upstream=loss`` takes both from the backward pass of the language-model loss
        through the whole model. ``upstream=synthetic`` applies autograd to the attention function
        of the reference alone, with standard normal gradients.
layer   the input of the layer and the gradient of its output come from the loss. Compared are the
        gradients of the input and of all weights and biases, including the inverse rotation of
        the rotary encoding.

Without a rotary encoding, the gradient of the key bias is exactly zero: a constant added to all
keys shifts all scores of a query alike, which the softmax ignores. Both implementations return
rounding errors. Its error is therefore measured relative to the gradient of the query bias.

Statistics (``pretrained_gradient_statistics.csv``)
---------------------------------------------------
Three conditions that differ in one respect each:

trained_loss       trained weights, gradient of the language-model loss
trained_synthetic  trained weights, normal upstream gradient of the same norm per sequence
shuffled_synthetic the same upstream gradient, but the entries of every weight matrix and bias are
                   permuted at random: same distribution of the entries, no learned structure

The input of the layer is the same real activation in all of them. The statistical unit is the
sequence (natural language, 128 tokens); mean, median and sample standard deviation are over
sequences. The loss is the mean next-token cross-entropy of a sequence.

upstream_norm        norm of the gradient of the layer output
relative_{q,k,v,z}   norm of the gradient of the encoded queries or keys, values or scores, divided
                     by the norm of the gradient of the head outputs
heads_{q}            effective number of heads: participation ratio of the head norms, over ``h``
positions_{q,k,v}    effective number of positions of a head, over ``T``
first_position_{k,v} share of the squared gradient norm at the first position
saturated            fraction of queries with a transmission below 1e-3
weight_similarity    mean cosine similarity of the attention weights of two heads
gradient_similarity  mean absolute cosine similarity of the score gradients of two heads
gradient_heads       effective number of heads from the score gradients, over ``h``
pair_correlation     Pearson correlation of the two similarities over all pairs of heads
accumulation_{k,v}   norm of the gradient of a shared head over the root mean square norm of its
                     ``r = h / g`` contributions: ``sqrt(r)`` if uncorrelated, ``r`` if equal
contribution_cosine_{k,v} mean cosine similarity of the contributions within a group

Run ``python -m experiments.pretrained_gradient_analysis`` from the repository root.
"""

from __future__ import annotations

import sys

import numpy as np

from attention import GroupedQueryAttention, LinearProjection, MultiHeadAttention, QKVProjection
from attention.analysis import (
    gradient_transmission,
    head_cosine_similarity,
    head_gradient_norms,
    head_gradient_redundancy,
    head_gradient_similarity,
    participation_ratio,
    position_norms,
)
from attention.analysis.pretrained import (
    AttentionTrace,
    PretrainedAttention,
    adapt_attention,
    attention_modules,
    record_attention,
    trace_arrays,
    trace_gradients,
)
from attention.backward import (
    LayerContext,
    LayerGradients,
    blockwise_attention_backward,
    blockwise_attention_forward,
    compare_gradients,
    key_value_contributions,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from attention.masking import causal_mask
from experiments.pretrained_common import (
    SEED,
    open_model,
    run_models,
    save,
    stage,
    summary_statistics,
)
from experiments.prompts import SAMPLES, build_tokens

LENGTH = 128
SATURATED = 1e-3
CONDITIONS = ("trained_loss", "trained_synthetic", "shuffled_synthetic")


def loss_gradients(model, tokens: np.ndarray):
    """Return the recorded traces after the backward pass of the summed sequence losses."""
    import torch

    model.requires_grad_(True)
    model.zero_grad()
    ids = torch.from_numpy(tokens)
    with record_attention(model) as traces:
        logits = model(ids, use_cache=False).logits
        losses = torch.nn.functional.cross_entropy(
            logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="none"
        )
        (losses.sum() / (ids.shape[1] - 1)).backward()
    return traces


# Validation


def core_errors(
    layer: PretrainedAttention, reference: AttentionTrace, upstream: np.ndarray, expected: dict
) -> dict[tuple[str, str], object]:
    """Compare the dense and blockwise backward pass of the core with ``expected``."""
    q, k, v = layer._fold(reference.encoded_query, reference.encoded_key, reference.value)
    folded = upstream.reshape(*q.shape[:4], v.shape[-1])
    _, dense = scaled_dot_product_attention_forward(q, k, v, causal_mask(q.shape[-2]))
    _, blocks = blockwise_attention_forward(
        q, k, v, causal=True, query_block_size=48, key_block_size=32
    )
    results = {
        "dense": scaled_dot_product_attention_backward(dense, folded),
        "blockwise": blockwise_attention_backward(blocks, folded),
    }
    return {
        (variant, name): compare_gradients(
            getattr(gradients, name).reshape(expected[name].shape), expected[name]
        )
        for variant, gradients in results.items()
        for name in ("query", "key", "value")
    }


def synthetic_reference(model, reference: AttentionTrace, upstream: np.ndarray) -> dict:
    """Differentiate the attention function of the reference with autograd."""
    import torch

    module = attention_modules(model)[0]
    function = sys.modules[type(module).__module__].eager_attention_forward
    leaves = [
        torch.from_numpy(a).requires_grad_()
        for a in (reference.encoded_query, reference.encoded_key, reference.value)
    ]
    length = upstream.shape[-2]
    allowed = torch.from_numpy(causal_mask(length))
    minimum = torch.finfo(leaves[0].dtype).min
    mask = torch.zeros(length, length, dtype=leaves[0].dtype).masked_fill(~allowed, minimum)
    heads, _ = function(module, *leaves, mask[None, None], scaling=module.scaling, dropout=0.0)
    heads.backward(torch.from_numpy(np.swapaxes(upstream, 1, 2).copy()))
    return {name: x.grad.numpy() for name, x in zip(("query", "key", "value"), leaves)}


def parameter_gradients(module) -> dict[str, np.ndarray]:
    """Return the gradients of the reference in the layout of :class:`LinearProjection`."""
    found = {}
    if hasattr(module, "c_attn"):
        weights = np.split(module.c_attn.weight.grad.numpy(), 3, axis=1)
        biases = np.split(module.c_attn.bias.grad.numpy(), 3)
        for name, weight, bias in zip(("query", "key", "value"), weights, biases):
            found[f"{name}.weight"], found[f"{name}.bias"] = weight, bias
        found["output.weight"] = module.c_proj.weight.grad.numpy()
        found["output.bias"] = module.c_proj.bias.grad.numpy()
        return found
    for name, linear in zip(
        ("query", "key", "value", "output"),
        (module.q_proj, module.k_proj, module.v_proj, module.o_proj),
    ):
        found[f"{name}.weight"] = linear.weight.grad.numpy().T
        if linear.bias is not None:
            found[f"{name}.bias"] = linear.bias.grad.numpy()
    return found


def layer_errors(module, gradients: LayerGradients, expected: AttentionTrace) -> dict:
    """Compare all gradients of a layer with those of the reference."""
    errors = {("dense", "input"): compare_gradients(gradients.input, expected.inputs)}
    for name, reference in parameter_gradients(module).items():
        projection, field = name.split(".")
        actual = getattr(getattr(gradients, projection), field)
        error = compare_gradients(actual, reference)
        if name == "key.bias" and hasattr(module, "c_attn"):  # exactly zero, see above
            scale = np.linalg.norm(gradients.query.bias)
            error = error._replace(
                max_relative=np.nan,
                normalized=float(np.linalg.norm(actual - reference) / (2 * scale)),
                cosine_similarity=np.nan,
            )
        errors["dense", name] = error
    return errors


# Statistics


def shuffled(layer: PretrainedAttention, rng: np.random.Generator) -> PretrainedAttention:
    """Return the layer with randomly permuted entries of every weight matrix and bias."""
    query, key, value, output = (
        LinearProjection(
            rng.permutation(p.weight.ravel()).reshape(p.weight.shape),
            None if p.bias is None else rng.permutation(p.bias),
        )
        for p in layer.projections
    )
    heads = layer.num_heads
    if isinstance(layer.layer, MultiHeadAttention):
        inner = MultiHeadAttention(QKVProjection(query, key, value), output, heads, causal=True)
    else:
        inner = GroupedQueryAttention(
            query, key, value, output, heads, layer.num_kv_heads, causal=True
        )
    return PretrainedAttention(inner, layer.rope_theta)


def statistics(
    trace: AttentionTrace, context: LayerContext, gradients: LayerGradients, upstream: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the metrics of the module documentation, one value per sequence."""
    inner = gradients.attention
    h = trace.weights.shape[1]
    length = trace.weights.shape[2]

    def norm(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x.astype(np.float64).reshape(len(x), -1), axis=-1)

    heads = norm(gradients.heads)
    operands = {"q": inner.query, "k": inner.key, "v": inner.value}
    result = {"upstream_norm": norm(upstream)}
    for name, gradient in (operands | {"z": inner.scores}).items():
        result[f"relative_{name}"] = norm(gradient) / heads
    result["heads_q"] = participation_ratio(head_gradient_norms(inner.query)) / h
    for name, gradient in operands.items():
        effective = participation_ratio(position_norms(gradient))
        result[f"positions_{name}"] = np.nanmean(effective, axis=-1) / length
    for name in ("k", "v"):
        squares = (position_norms(operands[name]) ** 2).sum(axis=1)
        result[f"first_position_{name}"] = squares[:, 0] / squares.sum(axis=-1)
    transmission = gradient_transmission(inner.scores, inner.weights)[:, :, 1:]
    result["saturated"] = (transmission < SATURATED).mean(axis=(1, 2))

    pairs = np.triu_indices(h, 1)
    weight_similarity = head_cosine_similarity(trace.weights)[:, *pairs]
    gradient_similarity = np.abs(head_gradient_similarity(inner.scores)[:, *pairs])
    result["weight_similarity"] = weight_similarity.mean(axis=-1)
    result["gradient_similarity"] = gradient_similarity.mean(axis=-1)
    result["gradient_heads"] = head_gradient_redundancy(inner.scores).effective_heads / h
    result["pair_correlation"] = np.array(
        [np.corrcoef(a, b)[0, 1] for a, b in zip(weight_similarity, gradient_similarity)]
    )
    groups = inner.key.shape[1]
    if groups < h:
        for name, parts, total in zip(
            ("k", "v"), key_value_contributions(context, gradients), (inner.key, inner.value)
        ):
            split = parts.reshape(len(parts), groups, h // groups, *parts.shape[2:])
            mean_square = (head_gradient_norms(split) ** 2).mean(axis=-1)
            result[f"accumulation_{name}"] = (
                head_gradient_norms(total) / np.sqrt(mean_square)
            ).mean(axis=-1)
            similarity = head_gradient_similarity(split)
            inside = similarity[..., *np.triu_indices(h // groups, 1)]
            result[f"contribution_cosine_{name}"] = np.nanmean(inside, axis=(-2, -1))
    return result


def run_model(name: str) -> tuple[list[dict], list[dict]]:
    validation, analysis = [], []
    rng = np.random.default_rng(SEED)
    for dtype in ("float32", "float64"):
        model, tokenizer = open_model(name, dtype)
        samples = range(SAMPLES) if dtype == "float32" else range(2)
        tokens = build_tokens(tokenizer, "natural_language", LENGTH, samples)
        traces = loss_gradients(model, tokens)
        modules = attention_modules(model)
        for index, module in enumerate(modules):
            layer = adapt_attention(model, index)
            reference, expected = trace_arrays(traces[index]), trace_gradients(traces[index])
            trace, context = layer.forward(reference.inputs)
            gradients = layer.backward(context, expected.output)
            noise = rng.standard_normal(reference.heads.shape).astype(dtype)
            autograd = {
                "query": expected.encoded_query,
                "key": expected.encoded_key,
                "value": expected.value,
            }
            comparisons = {
                ("core", "loss"): core_errors(layer, reference, expected.heads, autograd),
                ("core", "synthetic"): core_errors(
                    layer, reference, noise, synthetic_reference(model, reference, noise)
                ),
                ("layer", "loss"): layer_errors(module, gradients, expected),
            }
            validation += [
                {
                    "model": name,
                    "dtype": dtype,
                    "layer": index,
                    "scope": scope,
                    "upstream": upstream,
                    "variant": variant,
                    "gradient": quantity,
                    **{k: float(f"{v:.4g}") for k, v in error._asdict().items()},
                }
                for (scope, upstream), errors in comparisons.items()
                for (variant, quantity), error in errors.items()
            ]
            if dtype == "float64":
                continue
            upstream = rng.standard_normal(expected.output.shape).astype(dtype)
            pair = expected.output, upstream
            norms = (np.linalg.norm(g, axis=(1, 2), keepdims=True) for g in pair)
            upstream *= np.divide(*norms)
            control = shuffled(layer, rng)
            control_trace, control_context = control.forward(reference.inputs)
            conditions = zip(
                CONDITIONS,
                (
                    (trace, context, gradients, expected.output),
                    (trace, context, layer.backward(context, upstream), upstream),
                    (
                        control_trace,
                        control_context,
                        control.backward(control_context, upstream),
                        upstream,
                    ),
                ),
            )
            analysis += [
                {
                    "model": name,
                    "layer": index,
                    "stage": stage(index, len(modules)),
                    "condition": condition,
                    "metric": metric,
                    **summary_statistics(values),
                    "samples": len(values),
                }
                for condition, arguments in conditions
                for metric, values in statistics(*arguments).items()
            ]
    return validation, analysis


def main() -> None:
    parts = run_models(run_model, __doc__)
    validation = save("pretrained_gradient_validation.csv", (part[0] for part in parts))
    analysis = save("pretrained_gradient_statistics.csv", (part[1] for part in parts))
    for name in dict.fromkeys(row["model"] for row in validation):
        for dtype in ("float32", "float64"):
            for scope, upstream in (("core", "loss"), ("core", "synthetic"), ("layer", "loss")):
                errors = [
                    row["normalized"]
                    for row in validation
                    if (row["model"], row["dtype"], row["scope"], row["upstream"])
                    == (name, dtype, scope, upstream)
                ]
                print(name, dtype, scope, upstream, end=" ")
                print(f"normalised error: max {max(errors):.1e}, median {np.median(errors):.1e}")
        for metric in dict.fromkeys(row["metric"] for row in analysis if row["model"] == name):
            print(f"  {metric:<22}", end="")
            for condition in CONDITIONS:
                values = [
                    row["mean"]
                    for row in analysis
                    if (row["model"], row["metric"], row["condition"]) == (name, metric, condition)
                ]
                print(f"  {np.median(values):.3g} [{min(values):.3g}, {max(values):.3g}]", end="")
            print()


if __name__ == "__main__":
    main()
