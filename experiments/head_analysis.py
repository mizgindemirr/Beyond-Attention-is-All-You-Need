"""Head statistics of randomly initialised layers and of synthetic patterns.

The purpose is to exercise the analysis tools and to record the baseline produced by random
weights. The inputs carry no structure and the layers are untrained, so the numbers are
not evidence about trained models.

Glorot limits depend on the fan-out, so the narrower key matrix of a layer with fewer KV
heads has a larger variance: the keys have variance ``2 / (1 + g/h)`` instead of one. This
changes the scores independently of any sharing. Layers with ``g < h`` are therefore analysed
twice, with the plain initialisation and with keys rescaled to unit variance ("matched").

Run ``python -m experiments.head_analysis`` from the repository root.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import (
    GroupedQueryAttention,
    LinearProjection,
    causal_mask,
    combine_masks,
    expand_key_padding_mask,
    padding_mask,
    sliding_window_mask,
)
from attention.analysis import (
    effective_rank,
    head_divergence,
    head_entropy,
    head_redundancy,
    normalized_head_entropy,
    stable_rank,
)
from experiments.scaling_analysis import write_csv

D_MODEL = 256
SEED = 0
REPLICATES = 10
BASE_HEADS, BASE_LENGTH = 8, 128
WINDOW = 16
RESULTS = Path(__file__).parent / "results"


def build_mask(kind: str, length: int) -> tuple[np.ndarray | None, np.ndarray]:
    """Return ``(attention_mask, valid_queries)`` for a mask configuration."""
    valid = np.ones(length, dtype=bool)
    if kind == "none":
        return None, valid
    if kind == "causal":
        return causal_mask(length), valid
    if kind == "causal_padded":  # the last quarter of the sequence is padding
        valid = padding_mask(length - length // 4, max_length=length)
        return combine_masks(causal_mask(length), expand_key_padding_mask(valid)), valid
    if kind == "sliding_window":
        return sliding_window_mask(length, WINDOW, causal=True), valid
    raise ValueError(f"unknown mask {kind!r}")


def summarise(
    weights: np.ndarray, mask: np.ndarray | None, valid: np.ndarray
) -> dict[str, float]:
    """Reduce the statistics of one ``(h, T, S)`` tensor to scalars."""
    h = weights.shape[0]
    redundancy = head_redundancy(weights, query_mask=valid)
    pairs = ~np.eye(h, dtype=bool)
    divergence = head_divergence(weights, query_mask=valid)
    return {
        "entropy": float(head_entropy(weights, query_mask=valid).mean()),
        "normalized_entropy": float(
            normalized_head_entropy(weights, mask=mask, query_mask=valid).mean()
        ),
        "mean_cosine_similarity": float(redundancy.mean_similarity.mean()),
        "max_cosine_similarity": float(redundancy.max_similarity.mean()),
        "effective_heads": float(redundancy.effective_heads),
        "mean_js_divergence": float(divergence[pairs].mean()),
        "effective_rank": float(effective_rank(weights[:, valid]).mean()),
        "stable_rank": float(stable_rank(weights[:, valid]).mean()),
    }


def configurations() -> Iterator[tuple[int, int, int, str, str]]:
    """Yield ``(num_heads, num_kv_heads, length, mask, initialisation)``.

    One factor is varied at a time around a causal multi-head base configuration.
    """
    h, t = BASE_HEADS, BASE_LENGTH
    for heads in (2, 4, 8, 16):
        yield heads, heads, t, "causal", "glorot"
    for groups in (1, 2, 4):
        for initialisation in ("glorot", "matched"):
            yield h, groups, t, "causal", initialisation
    for length in (32, 512):
        yield h, h, length, "causal", "glorot"
    for mask in ("none", "causal_padded", "sliding_window"):
        yield h, h, t, mask, "glorot"


def random_layer_rows(replicates: int = REPLICATES) -> list[dict]:
    """Analyse randomly initialised layers; one independent layer per replicate."""
    rows = []
    for h, g, length, kind, initialisation in configurations():
        mask, valid = build_mask(kind, length)
        samples = []
        for replicate in range(replicates):
            rng = np.random.default_rng([SEED, h, g, length, replicate])
            layer = GroupedQueryAttention.initialize(D_MODEL, h, g, rng, dtype=np.float64)
            if initialisation == "matched":
                factor = math.sqrt((1 + g / h) / 2)
                layer = replace(layer, key=LinearProjection(factor * layer.key.weight))
            x = rng.standard_normal((length, D_MODEL))
            samples.append(summarise(layer(x, attention_mask=mask).weights, mask, valid))
        for metric in samples[0]:
            values = np.array([s[metric] for s in samples])
            rows.append(
                {
                    "num_heads": h,
                    "num_kv_heads": g,
                    "length": length,
                    "mask": kind,
                    "initialisation": initialisation,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "replicates": replicates,
                }
            )
    return rows


def synthetic_heads(length: int) -> dict[str, np.ndarray]:
    """Return head sets with known structure, each of shape ``(4, T, T)``."""
    identity = np.eye(length)
    uniform = np.full((length, length), 1.0 / length)
    shifts = [np.roll(identity, i, axis=1) for i in range(4)]
    return {
        "identical_identity": np.stack([identity] * 4),
        "identical_uniform": np.stack([uniform] * 4),
        "distinct_shifts": np.stack(shifts),
        "two_pairs": np.stack([shifts[0], shifts[0], shifts[1], shifts[1]]),
        "identity_and_uniform": np.stack([identity, identity, uniform, uniform]),
    }


def synthetic_rows(length: int = 32) -> list[dict]:
    """Analyse the synthetic head sets, whose statistics are known in closed form."""
    valid = np.ones(length, dtype=bool)
    return [
        {"pattern": name, "length": length, **summarise(weights, None, valid)}
        for name, weights in synthetic_heads(length).items()
    ]


def main() -> None:
    """Run both analyses and store the results."""
    rows = random_layer_rows()
    write_csv(RESULTS / "head_analysis_random.csv", rows)
    write_csv(RESULTS / "head_analysis_synthetic.csv", synthetic_rows())
    print(f"{len(rows)} statistics of randomly initialised layers written")


if __name__ == "__main__":
    main()
