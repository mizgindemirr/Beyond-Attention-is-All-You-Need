r"""Attention weights of pretrained models by layer, by input category and by head.

The weights are those of the reference implementation; the statistics are the functions of
:mod:`attention.analysis`. Every sample has 128 tokens unless the length is varied. Mean, median
and sample standard deviation are over 8 independent samples per category, see
``experiments/prompts.py``.

Metrics, per head and averaged over the queries
-----------------------------------------------
entropy, normalized_entropy   in nats; the latter divided by ln of the number of admissible keys
max_probability               largest weight of a row
effective_rank                exponential entropy of the normalised singular values, over T
distance                      mean distance to the attended key in tokens
previous, first, local        weight on key t - 1, on key 0, on the 8 most recent keys
repeated                      weight on earlier copies of the token of the query
continuation                  weight on the keys *after* earlier copies
``*_uniform``                 the same for uniform weights over the admissible keys

Queries without a target are not averaged, e.g. the first query for ``previous`` and ``first``.

Files
-----
``pretrained_layers.csv``        natural language: layer means over the heads, with head similarity
                                 and divergence; ``head_std`` is the scatter over the heads
``pretrained_conditions.csv``    the same metrics for other lengths and for padded inputs, evaluated
                                 with and without the masks; averaged over every third layer
``pretrained_heads.csv``         every head and category: sample means
``pretrained_categories.csv``    per category: mean over all heads and largest head
``pretrained_consistency.csv``   Spearman correlation over the heads of a statistic between natural
                                 language and another category: is it a property of the head?
``pretrained_position.csv``      Jensen-Shannon divergence of one head between two samples: small if
                                 its weights depend on the positions rather than on the tokens
``pretrained_retrieval.csv``     retrieval prompts: accuracy of the model, and weight of the last
                                 query on the token that it has to reproduce

Run ``python -m experiments.pretrained_attention_analysis`` from the repository root.
"""

from __future__ import annotations

import numpy as np

from attention import causal_mask
from attention.analysis import (
    attention_distance,
    attention_on_targets,
    continuation_targets,
    effective_rank,
    first_token_targets,
    head_divergence,
    head_entropy,
    head_redundancy,
    local_targets,
    max_probability,
    normalized_head_entropy,
    previous_token_targets,
    repeated_token_targets,
    uniform_attention,
)
from attention.analysis.pretrained import record_attention
from experiments.pretrained_common import (
    open_model,
    rounded,
    run_models,
    save,
    stage,
    summary_statistics,
)
from experiments.prompts import (
    CATEGORIES,
    RETRIEVAL,
    build_tokens,
    expected_answer,
    sample_rng,
)

LENGTH = 128
LENGTHS = (32, 128, 512)
WINDOW = 8
HEAD_METRICS = ("previous", "first", "local", "repeated", "continuation")


def attention_weights(model, tokens: np.ndarray, valid: np.ndarray | None = None):
    """Return the weights ``(layers, B, h, T, T)`` and the logits ``(B, V)`` of the end."""
    import torch

    mask = None if valid is None else torch.from_numpy(valid).long()
    with torch.no_grad(), record_attention(model) as traces:
        logits = model(torch.from_numpy(tokens), attention_mask=mask, use_cache=False).logits
    weights = np.stack([traces[i].weights.numpy() for i in sorted(traces)])
    return weights, logits[:, -1].numpy()


def targets(tokens: np.ndarray) -> dict[str, np.ndarray]:
    length = tokens.shape[-1]
    return {
        "previous": previous_token_targets(length),
        "first": first_token_targets(length),
        "local": local_targets(length, WINDOW),
        "repeated": repeated_token_targets(tokens),
        "continuation": continuation_targets(tokens),
    }


def weight_metrics(weights: np.ndarray, valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Statistics that depend on the weights alone, each ``(..., h)``."""
    length = weights.shape[-1]
    mask = causal_mask(length)
    if valid is not None:
        mask = mask & valid[:, np.newaxis, :]
    options = {"query_mask": valid}
    return {
        "entropy": head_entropy(weights, **options),
        "normalized_entropy": normalized_head_entropy(weights, mask=mask, **options),
        "max_probability": max_probability(weights, **options),
        "distance": attention_distance(weights, **options),
    }


def target_metrics(weights: np.ndarray, tokens: np.ndarray) -> dict[str, np.ndarray]:
    """Weight on the target sets, each ``(..., h)``; NaN without any target."""
    return {name: attention_on_targets(weights, t) for name, t in targets(tokens).items()}


def similarity_metrics(weights: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Relations between the heads of a layer, one value per sample."""
    pairs = ~np.eye(weights.shape[-3], dtype=bool)
    redundancy = head_redundancy(weights, query_mask=valid)
    return {
        "head_similarity": redundancy.mean_similarity.mean(axis=-1),
        "effective_heads": redundancy.effective_heads / weights.shape[-3],
        "head_divergence": head_divergence(weights, query_mask=valid)[..., pairs].mean(axis=-1),
    }


def layer_rows(name: str, weights: np.ndarray, tokens: np.ndarray) -> list[dict]:
    rows = []
    for index, layer in enumerate(weights):
        singular = np.linalg.svd(layer.astype(np.float64), compute_uv=False)
        per_head = weight_metrics(layer) | target_metrics(layer, tokens)
        per_head["effective_rank"] = effective_rank(layer) / LENGTH
        # Share of the squared Frobenius norm in the first singular direction.
        per_head["leading_direction"] = singular[..., 0] ** 2 / (singular**2).sum(axis=-1)
        values = {
            metric: (x.mean(axis=-1), float(x.mean(axis=0).std(ddof=1)))
            for metric, x in per_head.items()
        }
        values |= {metric: (x, "") for metric, x in similarity_metrics(layer).items()}
        rows += [
            {
                "model": name,
                "layer": index,
                "stage": stage(index, len(weights)),
                "metric": metric,
                **summary_statistics(samples),
                "head_std": scatter and rounded(scatter),
                "samples": len(samples),
            }
            for metric, (samples, scatter) in values.items()
        ]
    return rows


CONDITION_LAYERS = slice(None, None, 3)


def condition_rows(name: str, model, tokenizer) -> list[dict]:
    """Effect of the length, of padding, and of ignoring the masks in the statistics."""
    rows = []

    def add(condition: str, length: int, metrics: list[dict]) -> None:
        for metric in metrics[0]:
            samples = np.mean(
                [np.reshape(m[metric], (len(m[metric]), -1)).mean(axis=1) for m in metrics], axis=0
            )
            rows.append(
                {
                    "model": name,
                    "condition": condition,
                    "length": length,
                    "metric": metric,
                    **summary_statistics(samples),
                    "samples": len(samples),
                }
            )

    def metrics(layer: np.ndarray, tokens: np.ndarray, valid: np.ndarray | None) -> dict:
        found = weight_metrics(layer, valid) | similarity_metrics(layer, valid)
        for target, selected in targets(tokens).items():
            if target in ("previous", "first", "local"):
                found[target] = attention_on_targets(layer, selected, query_mask=valid)
        return found

    for length in LENGTHS:
        tokens = build_tokens(tokenizer, "natural_language", length)
        weights = attention_weights(model, tokens)[0][CONDITION_LAYERS]
        add("plain", length, [metrics(layer, tokens, None) for layer in weights])
        if length != LENGTH:
            continue
        unmasked = [
            {"normalized_entropy": normalized_head_entropy(layer)} for layer in weights
        ]
        add("mask_ignored", length, unmasked)
        # The same sequences with their last quarter replaced by padding.
        valid = np.broadcast_to(np.arange(length) < 3 * length // 4, tokens.shape)
        weights = attention_weights(model, tokens, valid)[0][CONDITION_LAYERS]
        add("padded", length, [metrics(layer, tokens, valid) for layer in weights])
        add("padding_ignored", length, [metrics(layer, tokens, None) for layer in weights])
    return rows


def category_rows(
    name: str, category: str, weights: np.ndarray, tokens: np.ndarray
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return the rows of every head, of the category and of the position dependence."""
    layers, _, heads, length, _ = weights.shape
    metrics: dict[str, np.ndarray] = {}
    for layer in weights:
        for metric, x in (weight_metrics(layer) | target_metrics(layer, tokens)).items():
            metrics.setdefault(metric, []).append(x)
    metrics = {metric: np.stack(x) for metric, x in metrics.items()}  # (layers, samples, h)
    # One head at a time, with the samples in the place of the heads.
    pairs = np.triu_indices(weights.shape[1], 1)
    by_head = np.moveaxis(weights, 1, 2)
    divergence = np.stack([head_divergence(x)[:, *pairs].mean(axis=-1) for x in by_head])
    uniform = uniform_attention(causal_mask(length))
    uniform = target_metrics(np.broadcast_to(uniform, (len(tokens), *uniform.shape)), tokens)

    means = {metric: x.mean(axis=1) for metric, x in metrics.items()}
    means["sample_divergence"] = divergence
    head_rows = [
        {
            "model": name,
            "category": category,
            "layer": layer,
            "head": head,
            **{metric: float(f"{x[layer, head]:.4g}") for metric, x in means.items()},
        }
        for layer in range(layers)
        for head in range(heads)
    ]
    summary = []
    for metric, x in metrics.items():
        layer, head = np.unravel_index(np.nanargmax(means[metric]), means[metric].shape) if (
            np.isfinite(means[metric]).any()
        ) else (-1, -1)
        baseline = float(np.mean(uniform[metric])) if metric in uniform else float("nan")
        samples = x.mean(axis=(0, 2))
        found = layer >= 0
        summary.append(
            {
                "model": name,
                "category": category,
                "metric": metric,
                **(summary_statistics(samples)),
                "uniform": rounded(baseline),
                "top_layer": int(layer),
                "top_head": int(head),
                "top_mean": rounded(means[metric][layer, head]) if found else float("nan"),
                "top_std": rounded(x[layer, :, head].std(ddof=1)) if found else float("nan"),
                "samples": len(samples),
            }
        )
    position = [
        {
            "model": name,
            "category": category,
            "layer": layer,
            "stage": stage(layer, layers),
            "sample_divergence": rounded(divergence[layer].mean()),
            "smallest_head": rounded(divergence[layer].min()),
        }
        for layer in range(layers)
    ]
    return head_rows, summary, position


def retrieval_rows(
    name: str, category: str, tokenizer, weights: np.ndarray, tokens: np.ndarray, logits: np.ndarray
) -> list[dict]:
    """Relate the prediction to the attention of the last query, per sample."""
    rows = []
    for sample in range(len(tokens)):
        answer = expected_answer(category, sample, sample_rng(category, sample))
        wanted = tokenizer(answer, add_special_tokens=False)["input_ids"][0]
        last = weights[:, sample, :, -1]  # (layers, h, T)
        ids = tokens[sample]
        if category == "long_range":
            sources = np.flatnonzero(ids == wanted)
        else:  # the value after the earlier copy of the final key, which may be several tokens
            text = [tokenizer.decode(ids[: i + 1]) for i in range(len(ids))]
            line = "\n" + text[-1].splitlines()[-1]
            start = text[-1].index(line + answer) + len(line)
            sources = np.array([next(i for i, t in enumerate(text) if len(t) > start)])
        on_source = last[..., sources].sum(axis=-1)
        layer, head = np.unravel_index(on_source.argmax(), on_source.shape)
        rows.append(
            {
                "model": name,
                "category": category,
                "sample": sample,
                "correct": bool(logits[sample].argmax() == wanted),
                "rank": int((logits[sample] > logits[sample, wanted]).sum()),
                "source_distance": int(len(ids) - 1 - sources[0]),
                "mean_weight": rounded(on_source.mean()),
                "uniform": rounded(len(sources) / len(ids)),
                "top_weight": rounded(on_source.max()),
                "top_layer": int(layer),
                "top_head": int(head),
                "heads_above_half": int((on_source > 0.5).sum()),
            }
        )
    return rows


def run_model(name: str) -> dict[str, list[dict]]:
    model, tokenizer = open_model(name)
    files: dict[str, list[dict]] = {
        "conditions": condition_rows(name, model, tokenizer),
        "layers": [],
        "heads": [],
        "categories": [],
        "position": [],
        "retrieval": [],
    }
    for category in CATEGORIES:
        tokens = build_tokens(tokenizer, category, LENGTH)
        weights, logits = attention_weights(model, tokens)
        if category == "natural_language":
            files["layers"] = layer_rows(name, weights, tokens)
        for file, rows in zip(
            ("heads", "categories", "position"), category_rows(name, category, weights, tokens)
        ):
            files[file] += rows
        if category in RETRIEVAL:
            files["retrieval"] += retrieval_rows(
                name, category, tokenizer, weights, tokens, logits
            )
    return files


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Return the Spearman correlation; ties are ranked in the order of the heads."""
    ranks = [np.argsort(np.argsort(a, kind="stable"), kind="stable") for a in (x, y)]
    return float(np.corrcoef(*ranks)[0, 1])


def consistency_rows(heads: list[dict]) -> list[dict]:
    """Compare the order of the heads between natural language and the other categories."""
    values: dict[tuple, list[float]] = {}
    for row in heads:
        for metric in ("normalized_entropy", "previous", "first", "local"):
            key = (row["model"], metric, row["category"])
            values.setdefault(key, []).append(float(row[metric]))
    return [
        {
            "model": model,
            "metric": metric,
            "category": category,
            "rank_correlation": rounded(
                rank_correlation(values[model, metric, "natural_language"], x)
            ),
            "heads": len(x),
        }
        for (model, metric, category), x in values.items()
        if category != "natural_language"
    ]


def main() -> None:
    parts = run_models(run_model, __doc__)
    rows = {
        file: save(f"pretrained_{file}.csv", (part[file] for part in parts)) for file in parts[0]
    }
    for row in save("pretrained_consistency.csv", [consistency_rows(rows["heads"])]):
        print(*row.values())
    models = list(dict.fromkeys(row["model"] for row in rows["layers"]))
    print("natural language, mean over the layers of a stage")
    for name in models:
        for metric in dict.fromkeys(row["metric"] for row in rows["layers"]):
            print(f"{name:<14}{metric:<20}", end="")
            for part in ("early", "middle", "late"):
                values = [
                    row["mean"]
                    for row in rows["layers"]
                    if (row["model"], row["metric"], row["stage"]) == (name, metric, part)
                ]
                print(f"{np.mean(values):10.3g}", end="")
            print()
    for row in rows["categories"]:
        if row["metric"] in HEAD_METRICS + ("normalized_entropy",):
            print(*(row[k] for k in ("model", "category", "metric", "mean", "uniform")), end=" ")
            print(f"top L{row['top_layer']}H{row['top_head']}", end=" ")
            print(f"{row['top_mean']} +- {row['top_std']}")
    for name in models:
        for category in RETRIEVAL:
            found = [
                r for r in rows["retrieval"] if (r["model"], r["category"]) == (name, category)
            ]
            correct = sum(r["correct"] for r in found)
            print(name, category, f"{correct}/{len(found)} correct, top", end=" ")
            print([(r["top_weight"], r["top_layer"], r["top_head"]) for r in found])


if __name__ == "__main__":
    main()
