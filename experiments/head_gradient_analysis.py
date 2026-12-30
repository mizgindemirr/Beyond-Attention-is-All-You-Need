r"""Gradients of the individual heads and their relation to the attention weights.

Question: do heads with similar attention weights receive similar gradients?

Setup
-----
Causal multi-head layers with ``d = 128``, eight heads and ``T = 64``. The matrices of head ``i``
are mixtures ``W_i = sqrt(1 - rho_i^2) A_i + rho_i A`` of an individual matrix ``A_i`` and a matrix
``A`` common to all heads, both with independent normal entries of variance ``1 / d``. The
distribution of every single head is the same for all ``rho``. Conditions:

independent  ``rho_i = 0``
attention    ``W_Q`` and ``W_K`` are mixed with the given ``rho``, ``W_V`` and ``W_O`` independent
all          all four matrices are mixed with ``rho``
graded       ``rho_i = i / (h - 1)`` for ``W_Q`` and ``W_K`` (``graded_attention``) or for all
             matrices (``graded_all``), so that the pairs of one layer differ in similarity

The loss is ``L = sum(R * Y)`` with standard normal ``R``.

Metrics
-------
``*_similarity``   mean signed cosine similarity over all pairs of different heads
``*_effective``    effective number of heads derived from the same similarities
``pair_correlation_*``  Pearson correlation, over the 28 pairs of a layer, between the
                   similarity of the weights and that of the gradients
``norm_participation``  effective number of heads that carry the squared gradient norm
``scores_kurtosis`` kurtosis of the non-zero entries of ``dL/dZ`` (3 for a normal distribution)

``scores``, ``query`` and ``value`` denote the gradients of the scores and of the head slices of
``W_Q`` and ``W_V``.

Run ``python -m experiments.head_gradient_analysis`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from attention import LinearProjection, MultiHeadAttention, QKVProjection
from attention.analysis import (
    effective_rank,
    head_cosine_similarity,
    head_entropy,
    head_gradient_norms,
    head_gradient_redundancy,
    head_gradient_similarity,
    head_redundancy,
    participation_ratio,
    split_head_parameters,
)
from attention.backward import multi_head_attention_backward, multi_head_attention_forward
from experiments.replicates import print_metrics, summarise
from experiments.scaling_analysis import write_csv

D_MODEL, HEADS, LENGTH = 128, 8, 64
SEED = 0
REPLICATES = 20
CONDITIONS = (
    ("independent", 0.0),
    ("attention", 0.5),
    ("attention", 0.9),
    ("attention", 1.0),
    ("all", 0.5),
    ("all", 0.9),
    ("all", 1.0),
    ("graded_attention", None),
    ("graded_all", None),
)
RESULTS = Path(__file__).parent / "results"


def mixed_layer(
    condition: str, rho: float | None, rng: np.random.Generator
) -> MultiHeadAttention:
    """Create a layer whose heads share the given fraction of their weights."""
    width = D_MODEL // HEADS
    mixing = np.linspace(0, 1, HEADS) if rho is None else np.full(HEADS, rho)
    mixing = mixing[:, np.newaxis, np.newaxis]

    def matrix(shared: bool) -> np.ndarray:
        """Return ``(d, h * width)`` with one mixture per head."""
        own = rng.standard_normal((HEADS, D_MODEL, width))
        common = rng.standard_normal((D_MODEL, width))
        share = mixing if shared else 0.0
        heads = np.sqrt(1 - share**2) * own + share * common
        return np.swapaxes(heads, 0, 1).reshape(D_MODEL, -1) / D_MODEL**0.5

    everything = condition in ("all", "graded_all")
    return MultiHeadAttention(
        QKVProjection(
            LinearProjection(matrix(True)),
            LinearProjection(matrix(True)),
            LinearProjection(matrix(everything)),
        ),
        LinearProjection(matrix(everything).T.copy()),
        HEADS,
        causal=True,
    )


def measure(
    condition: str, rho: float | None, replicate: int
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Return the scalar metrics and the similarity matrices of one layer."""
    rng = np.random.default_rng([SEED, replicate])
    layer = mixed_layer(condition, rho, rng)
    x, upstream = rng.standard_normal((2, LENGTH, D_MODEL))
    result, context = multi_head_attention_forward(layer, x)
    gradients = multi_head_attention_backward(context, upstream)
    tensors = {
        "scores": gradients.attention.scores,
        "query": split_head_parameters(gradients.query.weight, HEADS),
        "value": split_head_parameters(gradients.value.weight, HEADS),
    }
    similarities = {"weights": head_cosine_similarity(result.weights)} | {
        name: head_gradient_similarity(g) for name, g in tensors.items()
    }
    pairs = np.triu_indices(HEADS, k=1)
    metrics = {
        "entropy": float(head_entropy(result.weights).mean()),
        "effective_rank": float(effective_rank(result.weights).mean()),
        "weights_effective": float(head_redundancy(result.weights).effective_heads),
    }
    for name, matrix in similarities.items():
        metrics[f"{name}_similarity"] = float(matrix[pairs].mean())
    for name, g in tensors.items():
        norms = head_gradient_norms(g)
        metrics[f"{name}_effective"] = float(head_gradient_redundancy(g).effective_heads)
        metrics[f"{name}_norm"] = float(norms.mean())
        metrics[f"{name}_norm_participation"] = float(participation_ratio(norms))
        if similarities["weights"][pairs].std() > 1e-9:  # undefined for identical heads
            metrics[f"pair_correlation_{name}"] = float(
                np.corrcoef(similarities["weights"][pairs], similarities[name][pairs])[0, 1]
            )
    entries = tensors["scores"][tensors["scores"] != 0]
    metrics["scores_kurtosis"] = float(np.mean(entries**4) / np.mean(entries**2) ** 2)
    return metrics, similarities


def run_experiment(replicates: int = REPLICATES) -> tuple[list[dict], list[dict]]:
    """Return ``(summary rows, similarity of every head pair)``."""
    summary, pairs = [], []
    for condition, rho in CONDITIONS:
        configuration = {"condition": condition, "rho": "" if rho is None else rho}
        samples = []
        for replicate in range(replicates):
            metrics, similarities = measure(condition, rho, replicate)
            samples.append(metrics)
            for i, j in zip(*np.triu_indices(HEADS, k=1)):
                pairs.append(
                    {**configuration, "replicate": replicate, "head_i": i, "head_j": j}
                    | {n: float(matrix[i, j]) for n, matrix in similarities.items()}
                )
        summary += summarise(configuration, samples)
    return summary, pairs


def main() -> None:
    """Run the experiment and store the results."""
    summary, pairs = run_experiment()
    write_csv(RESULTS / "head_gradient_analysis.csv", summary)
    write_csv(RESULTS / "head_gradient_pairs.csv", pairs)
    print_metrics(summary, "condition", "rho")


if __name__ == "__main__":
    main()
