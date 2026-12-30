r"""Accumulation of gradients in shared key/value heads.

Setup
-----
Grouped-query layers with ``h`` query heads of dimension 16 and ``g`` key/value heads are applied
to 64 standard normal tokens of dimension 128. All weights are normal with variance
``1 / d_in``, so queries, keys and values have unit variance for every ``g``; Glorot limits would
depend on ``g``. ``g = h`` is multi-head and ``g = 1`` multi-query attention.

Equivalent starting point: every layer is compared with the multi-head layer whose key/value
heads are copies of the shared ones. Both compute the same function, so they differ only in
what their gradients accumulate.

Query heads are either ``independent``, or ``identical`` within a group (equal ``W_Q`` and
``W_O`` blocks), which is the opposite extreme.

Theory
------
A shared head receives the sum of ``r = h / g`` contributions. If these have equal norms and a
mean pairwise cosine ``c``, the norm of the sum is ``sqrt(r (1 + (r - 1) c))`` times the norm of one
contribution: ``sqrt(r)`` for uncorrelated and ``r`` for identical contributions.

Metrics (for ``key`` and ``value``)
-----------------------------------
accumulation_*   norm of the shared gradient divided by the root mean square norm of its
                 contributions, averaged over the KV heads
cosine_*         mean cosine similarity of the contributions within a group
head_*           mean Frobenius norm of the gradient of one KV head
contribution_*   root mean square norm of the contribution of one query head
weight_*         norm of the gradient of ``W_K`` or ``W_V``
copied_weight_*  the same for the equivalent multi-head layer
query_deviation  relative difference of the ``W_Q`` gradients of the two layers

The loss is ``L = sum(R * Y)`` with standard normal ``R``.

Run ``python -m experiments.shared_kv_gradients`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from attention import (
    GroupedQueryAttention,
    LinearProjection,
    MultiHeadAttention,
    QKVProjection,
)
from attention.analysis import head_gradient_norms, head_gradient_similarity
from attention.backward import (
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    key_value_contributions,
    multi_head_attention_backward,
    multi_head_attention_forward,
)
from experiments.replicates import print_metrics, summarise
from experiments.scaling_analysis import write_csv

D_MODEL, D_HEAD, LENGTH = 128, 16, 64
SEED = 0
REPLICATES = 20
HEADS = (2, 4, 8, 16)
RESULTS = Path(__file__).parent / "results"


def build_layer(
    num_heads: int, num_kv_heads: int, identical: bool, rng: np.random.Generator
) -> GroupedQueryAttention:
    """Create a layer with unit-variance queries, keys and values."""
    repeats = num_heads // num_kv_heads

    def blocks(count: int) -> np.ndarray:
        return rng.standard_normal((count, D_MODEL, D_HEAD)) / D_MODEL**0.5

    def join(heads: np.ndarray) -> np.ndarray:
        return np.swapaxes(heads, 0, 1).reshape(D_MODEL, -1)

    def per_query_head() -> np.ndarray:
        if identical:
            return join(np.repeat(blocks(num_kv_heads), repeats, axis=0))
        return join(blocks(num_heads))

    return GroupedQueryAttention(
        LinearProjection(per_query_head()),
        LinearProjection(join(blocks(num_kv_heads))),
        LinearProjection(join(blocks(num_kv_heads))),
        LinearProjection(per_query_head().T.copy()),
        num_heads,
        num_kv_heads,
    )


def replicated(layer: GroupedQueryAttention) -> MultiHeadAttention:
    """Return the multi-head layer with explicit copies of the shared heads."""
    groups, repeats = layer.num_kv_heads, layer.num_heads // layer.num_kv_heads

    def copy(projection: LinearProjection) -> LinearProjection:
        blocks = projection.weight.reshape(projection.d_in, groups, -1)
        return LinearProjection(
            np.repeat(blocks, repeats, axis=1).reshape(projection.d_in, -1)
        )

    return MultiHeadAttention(
        QKVProjection(layer.query, copy(layer.key), copy(layer.value)),
        layer.output,
        layer.num_heads,
    )


def measure(
    num_heads: int, num_kv_heads: int, identical: bool, replicate: int
) -> dict[str, float]:
    """Differentiate a layer and its multi-head equivalent and return all metrics."""
    rng = np.random.default_rng([SEED, num_heads, num_kv_heads, replicate])
    layer = build_layer(num_heads, num_kv_heads, identical, rng)
    x, upstream = rng.standard_normal((2, LENGTH, D_MODEL))
    _, context = grouped_query_attention_forward(layer, x)
    shared = grouped_query_attention_backward(context, upstream)
    _, copied_context = multi_head_attention_forward(replicated(layer), x)
    copied = multi_head_attention_backward(copied_context, upstream)

    repeats = num_heads // num_kv_heads
    metrics: dict[str, float] = {}
    for name, contributions in zip(
        ("key", "value"), key_value_contributions(context, shared)
    ):
        grouped = contributions.reshape(num_kv_heads, repeats, LENGTH, D_HEAD)
        squares = np.mean(head_gradient_norms(grouped) ** 2, axis=-1)
        accumulated = head_gradient_norms(getattr(shared.attention, name))
        metrics[f"accumulation_{name}"] = float(np.mean(accumulated / np.sqrt(squares)))
        if repeats > 1:
            pairs = np.triu_indices(repeats, k=1)
            similarity = head_gradient_similarity(grouped)
            metrics[f"cosine_{name}"] = float(similarity[:, pairs[0], pairs[1]].mean())
        metrics[f"head_{name}"] = float(accumulated.mean())
        metrics[f"contribution_{name}"] = float(np.sqrt(squares.mean()))
        for prefix, gradients in (("weight", shared), ("copied_weight", copied)):
            metrics[f"{prefix}_{name}"] = float(
                np.linalg.norm(getattr(gradients, name).weight)
            )
    metrics["query_deviation"] = float(
        np.linalg.norm(shared.query.weight - copied.query.weight)
        / np.linalg.norm(copied.query.weight)
    )
    return metrics


def run_experiment(replicates: int = REPLICATES) -> list[dict]:
    """Return the summary rows of all valid head layouts."""
    rows = []
    for num_heads in HEADS:
        for num_kv_heads in (g for g in (1, *HEADS) if num_heads % g == 0):
            for identical in (False, True):
                if identical and num_kv_heads == num_heads:
                    continue  # one query head per group: nothing is shared
                samples = [
                    measure(num_heads, num_kv_heads, identical, r)
                    for r in range(replicates)
                ]
                configuration = {
                    "num_heads": num_heads,
                    "num_kv_heads": num_kv_heads,
                    "query_heads": "identical" if identical else "independent",
                }
                rows += summarise(configuration, samples)
    return rows


def main() -> None:
    """Run the experiment and store the results."""
    rows = run_experiment()
    write_csv(RESULTS / "shared_kv_gradients.csv", rows)
    print_metrics(rows, "num_heads", "num_kv_heads", "query_heads")


if __name__ == "__main__":
    main()
