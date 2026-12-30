r"""Dependence of attention gradients on the sequence length.

A multi-head layer (``d = 64``, four heads, no bias) with fixed weights per replicate is
applied to independent standard normal tokens, with and without a causal mask. The loss is
``L = sum(R * Y)`` with standard normal ``R``, so every output position contributes a gradient of
the same expected size and the total grows with the number of positions by construction.
Dividing the loss by the length ``T`` divides every gradient by ``T``.

Metrics
-------
total_*         Frobenius norm of the gradient of the whole array
per_token_*     ``total / sqrt(T)``, the root mean square of the norms of the single tokens
effective_*     participation ratio of the token norms divided by ``T``: one if all tokens
                receive gradients of equal norm, ``1/T`` if a single token receives all
first_quarter_* share of the squared norm carried by the first quarter of the positions;
                0.25 for a uniform distribution
weight_*        Frobenius norm of the gradients of the projection matrices
entropy, normalized_entropy
                of the attention weights

``input`` is the layer input, the other names are the heads' queries, keys and values.

Run ``python -m experiments.sequence_gradient_analysis`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from attention import MultiHeadAttention, causal_mask
from attention.analysis import (
    head_entropy,
    normalized_head_entropy,
    participation_ratio,
    position_norms,
)
from attention.backward import multi_head_attention_backward, multi_head_attention_forward
from experiments.layer_parameters import get_parameter_gradients
from experiments.replicates import print_metrics, summarise
from experiments.scaling_analysis import write_csv

LENGTHS = (16, 32, 64, 128, 256, 512, 1024)
D_MODEL, HEADS = 64, 4
SEED = 0
REPLICATES = 10
RESULTS = Path(__file__).parent / "results"


def measure(length: int, causal: bool, replicate: int) -> dict[str, float]:
    """Differentiate one layer and return all metrics.

    The weights depend on the replicate only, so all lengths use the same layers.
    """
    layer = MultiHeadAttention.initialize(
        D_MODEL,
        HEADS,
        np.random.default_rng([SEED, replicate]),
        causal=causal,
        dtype=np.float64,
    )
    rng = np.random.default_rng([SEED, replicate, length])
    x, upstream = rng.standard_normal((2, length, D_MODEL))
    result, context = multi_head_attention_forward(layer, x)
    gradients = multi_head_attention_backward(context, upstream)
    inner = gradients.attention
    metrics: dict[str, float] = {}
    for name, array in (
        ("input", gradients.input),
        ("query", inner.query),
        ("key", inner.key),
        ("value", inner.value),
    ):
        # Token norms over all heads: (h, T, d) -> (T, h * d).
        rows = array if array.ndim == 2 else np.swapaxes(array, 0, 1).reshape(length, -1)
        norms = position_norms(rows)
        total = float(np.linalg.norm(norms))
        quarter = float(np.sum(norms[: length // 4] ** 2))
        metrics[f"total_{name}"] = total
        metrics[f"per_token_{name}"] = total / length**0.5
        metrics[f"effective_{name}"] = float(participation_ratio(norms)) / length
        metrics[f"first_quarter_{name}"] = quarter / total**2
    metrics["total_scores"] = float(np.linalg.norm(inner.scores))
    for name, array in get_parameter_gradients(gradients).items():
        metrics[f"weight_{name.removesuffix('.weight')}"] = float(np.linalg.norm(array))
    mask = causal_mask(length) if causal else None
    metrics["entropy"] = float(head_entropy(result.weights).mean())
    metrics["normalized_entropy"] = float(
        normalized_head_entropy(result.weights, mask=mask).mean()
    )
    return metrics


def run_experiment(
    replicates: int = REPLICATES, lengths: tuple[int, ...] = LENGTHS
) -> list[dict]:
    """Return the summary rows of all lengths and masks."""
    rows = []
    for causal in (False, True):
        for length in lengths:
            samples = [measure(length, causal, r) for r in range(replicates)]
            rows += summarise({"causal": causal, "length": length}, samples)
    return rows


def main() -> None:
    """Run the experiment and store the results."""
    rows = run_experiment()
    write_csv(RESULTS / "sequence_gradient_analysis.csv", rows)
    print_metrics(rows, "causal", "length")


if __name__ == "__main__":
    main()
