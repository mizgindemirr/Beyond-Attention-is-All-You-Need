"""Numerical agreement of this package with the reference model on real weights and activations.

The reference is the attention module of the Transformers library with its ``eager`` attention
function. Its tensors are recorded during a forward pass of the whole model, so every layer sees
its real input. Two comparisons are kept apart:

core    queries and keys *after* the position encoding, and values, are taken from the reference.
        The result depends on the attention function only.
layer   the input of the module is taken from the reference. The result also depends on the
        projections and the position encoding.

Variants are dense and blockwise attention (blocks of 48 x 32, which divide no length), and for the
layer the cached evaluation in chunks of 1, 7, 24 and then 32 tokens. ``weights`` of the blockwise
variant come from its optional second pass.

Inputs: two natural texts and one sequence of random tokens per length. The padded configuration
replaces the last quarter of the second sequence by padding, with the default positions.

Error measures over all elements of a batch: maximum and mean absolute error, root mean square
error, ``|a - r| / |r|`` and cosine similarity with Euclidean norms. For ``scores``, only causal
pairs count: the others are masked and never used.

The error of a score is about ``eps kappa`` with ``kappa = s max_j sum_i |q_i k_ji|``, and it enters
the weights as a relative error. Layers with large scores therefore agree less closely. For the
heads of the core, ``bound_ratio`` is the largest ratio of the error to the first-order bound
``2 eps (1 + kappa) (W |V|)`` of ``tests/test_reference.py``, with the ``eps`` of float32 because
the reference of the ``llama`` and ``qwen2`` types evaluates the softmax in float32 for every dtype.
``max_score`` is the largest score in magnitude.

``pretrained_position_encoding.csv`` compares the rotary angles of float32, which the reference
uses, with float64.

Run ``python -m experiments.pretrained_reconstruction`` from the repository root.
"""

from __future__ import annotations

import numpy as np

from attention.analysis.pretrained import (
    AttentionTrace,
    PretrainedAttention,
    adapt_attention,
    record_attention,
    rotary_embedding,
    trace_arrays,
)
from experiments.pretrained_common import open_model, run_models, save
from experiments.prompts import build_tokens

LENGTHS = (8, 32, 128, 512)
FULL_LENGTH = 128  # every layer; the other lengths use the first, a middle and the last layer
BLOCKS = (48, 32)
CHUNKS = (1, 7, 24)
LAYER = AttentionTrace._fields[1:]


def errors(actual: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Return the error measures of the module documentation, evaluated in float64."""
    a, r = np.asarray(actual, np.float64), np.asarray(reference, np.float64)
    if a.shape != r.shape:
        raise ValueError(f"shapes differ: {a.shape} and {r.shape}")
    difference = a - r
    norm = np.linalg.norm(r)
    return {
        "max_absolute": float(np.abs(difference).max()),
        "mean_absolute": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "relative_l2": float(np.linalg.norm(difference) / norm),
        "one_minus_cosine": float(
            np.sum((a / np.linalg.norm(a) - r / norm) ** 2) / 2  # free of cancellation
        ),
    }


def bound_ratio(layer: PretrainedAttention, reference: AttentionTrace, heads: np.ndarray) -> float:
    """Return the largest error of ``heads`` in units of its first-order bound."""
    shared = layer.num_heads // layer.num_kv_heads
    q, k, v = (
        np.abs(a.astype(np.float64))
        for a in (reference.encoded_query, reference.encoded_key, reference.value)
    )
    k, v = np.repeat(k, shared, axis=1), np.repeat(v, shared, axis=1)
    products = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    kappa = np.where(np.tri(q.shape[2], dtype=bool), products, 0).max(axis=-1, keepdims=True)
    bound = 2 * np.finfo(np.float32).eps * (1 + kappa) * (reference.weights @ v)
    error = np.abs(heads.astype(np.float64) - reference.heads)
    return float((error / np.maximum(bound, np.finfo(np.float32).tiny)).max())


def batch(tokenizer, length: int) -> np.ndarray:
    return np.concatenate(
        [
            build_tokens(tokenizer, "natural_language", length, range(2)),
            build_tokens(tokenizer, "random_tokens", length, range(1)),
        ]
    )


def evaluate_layer(
    layer: PretrainedAttention, reference: AttentionTrace, valid: np.ndarray | None
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Return ``{(scope, variant, quantity): errors}`` of one recorded layer."""
    result = {}
    length = reference.inputs.shape[1]
    causal = np.tri(length, dtype=bool)
    max_score = float(np.abs(reference.scores[..., causal]).max())

    def add(scope: str, variant: str, quantity: str, actual: np.ndarray) -> None:
        expected = getattr(reference, quantity)
        ratio = ""
        if scope == "core" and quantity == "heads":
            ratio = bound_ratio(layer, reference, actual)
        if quantity == "scores":
            actual, expected = actual[..., causal], expected[..., causal]
        measured = errors(actual, expected)
        result[scope, variant, quantity] = measured | {"bound_ratio": ratio, "max_score": max_score}

    operands = reference.encoded_query, reference.encoded_key, reference.value
    masks = {"key_padding_mask": valid}
    heads, weights = layer.attend(*operands, **masks)
    add("core", "dense", "heads", heads)
    add("core", "dense", "weights", weights)
    options = {"query_block_size": BLOCKS[0], "key_block_size": BLOCKS[1], "return_weights": True}
    heads, weights = layer.attend_blockwise(*operands, **masks, **options)
    add("core", "blockwise", "heads", heads)
    add("core", "blockwise", "weights", weights)

    trace, _ = layer.forward(reference.inputs, **masks)
    for quantity in LAYER:
        add("layer", "dense", quantity, getattr(trace, quantity))
    for variant, blocks in (("cached", ()), ("cached_blockwise", BLOCKS)):
        add("layer", variant, "output", cached_output(layer.cached(*blocks), reference, valid))
    return result


def cached_output(cached, reference: AttentionTrace, valid: np.ndarray | None) -> np.ndarray:
    """Evaluate a layer in chunks and return the output of all positions."""
    x = reference.inputs
    cache = cached.new_cache(x.shape[0], capacity=x.shape[1])
    outputs, start = [], 0
    sizes = iter(CHUNKS)
    while start < x.shape[1]:
        stop = min(start + next(sizes, 32), x.shape[1])
        mask = None if valid is None else valid[:, start:stop]
        outputs.append(cached.decode(x[:, start:stop], cache, key_padding_mask=mask).output)
        start = stop
    return np.concatenate(outputs, axis=1)


def run_model(name: str) -> tuple[list[dict], list[dict]]:
    import torch

    rows = []
    for dtype in ("float32", "float64"):
        model, tokenizer = open_model(name, dtype)
        layers = model.config.num_hidden_layers
        sampled = (0, layers // 2, layers - 1)
        configurations = [(length, False) for length in LENGTHS] + [(FULL_LENGTH, True)]
        for length, padded in configurations if dtype == "float32" else [(FULL_LENGTH, False)]:
            selected = range(layers) if length == FULL_LENGTH else sampled
            tokens = batch(tokenizer, length)
            valid = np.ones(tokens.shape, dtype=bool)
            if padded:
                valid[1, 3 * length // 4 :] = False
            with torch.no_grad(), record_attention(model, selected) as traces:
                model(
                    torch.from_numpy(tokens),
                    attention_mask=torch.from_numpy(valid).long(),
                    use_cache=False,
                )
            for index in selected:
                layer = adapt_attention(model, index)
                reference = trace_arrays(traces[index])
                measured = evaluate_layer(layer, reference, valid if padded else None)
                rows += [
                    {
                        "model": name,
                        "dtype": dtype,
                        "layer": index,
                        "length": length,
                        "padded": padded,
                        "scope": scope,
                        "variant": variant,
                        "quantity": quantity,
                        **{k: v and float(f"{v:.4g}") for k, v in values.items()},
                    }
                    for (scope, variant, quantity), values in measured.items()
                ]
    return rows, position_rows(name, layer)


def position_rows(name: str, layer: PretrainedAttention) -> list[dict]:
    """Error of the rotary cosines and sines in float32 against float64."""
    if layer.rope_theta is None:
        return []
    d_k = layer.projections[0].d_out // layer.num_heads
    rows = []
    for start in (0, 1024, 8000):
        single = rotary_embedding(128, d_k, layer.rope_theta, start_position=start)
        double = rotary_embedding(
            128, d_k, layer.rope_theta, start_position=start, dtype=np.float64
        )
        error = max(float(np.abs(a - b).max()) for a, b in zip(single, double))
        rows.append({"model": name, "start_position": start, "max_absolute": error})
    return rows


def main() -> None:
    parts = run_models(run_model, __doc__)
    rows = save("pretrained_reconstruction.csv", (part[0] for part in parts))
    save("pretrained_position_encoding.csv", (part[1] for part in parts))
    for name in dict.fromkeys(row["model"] for row in rows):
        for dtype in ("float32", "float64"):
            for scope, quantity in (("core", "weights"), ("core", "heads"), ("layer", "output")):
                key = (name, dtype, scope, quantity)
                fields = ("model", "dtype", "scope", "quantity")
                members = [row for row in rows if tuple(row[k] for k in fields) == key]
                relative = [row["relative_l2"] for row in members]
                ratio = max((row["bound_ratio"] or 0) for row in members)
                print(*key, f"relative L2: max {max(relative):.1e}", end=" ")
                print(f"median {np.median(relative):.1e}, bound ratio {ratio:.2g}")


if __name__ == "__main__":
    main()
