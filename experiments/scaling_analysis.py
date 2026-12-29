"""Effect of the ``1 / sqrt(d_k)`` factor on dot-product attention.

Setup
-----
Queries and keys have independent standard normal entries. For every ``d_k`` and every
replicate, scaled and unscaled attention are evaluated on the *same* queries and keys.
Each metric is averaged over the queries of a replicate; replicates use independent
random streams, and the mean and sample standard deviation over replicates are reported.
Queries of one replicate share their keys and are therefore not independent, which is
why the replicate is the statistical unit.

Metrics
-------
score_variance        sample variance of all scores of a replicate
entropy               Shannon entropy of the attention weights in nats
max_probability       largest attention weight of a query
saturation            fraction of queries whose largest weight is >= 0.99
jacobian_norm         mean Frobenius norm of J = diag(p) - p p^T
jacobian_norm_median  median of the same norm over the queries of a replicate

J is the derivative of the softmax with respect to its own input, that is, with respect
to the scores after scaling.

Reference
---------
Conditioned on a query, the scores are i.i.d. normal with variance ``s^2 |q|^2``, which
concentrates at ``s^2 d_k``. The reference column therefore holds the same metrics for
i.i.d. ``N(0, s^2 d_k)`` logits, estimated from an independent random stream. For
score_variance it is the exact value ``s^2 d_k``.

Run ``python experiments/scaling_analysis.py`` after installing the package.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from attention import dot_product_scores, scaled_dot_product_attention, softmax

KEY_DIMENSIONS = (16, 32, 64, 128, 256, 512, 1024)
VARIANTS = ("scaled", "unscaled")
METRICS = (
    "score_variance",
    "entropy",
    "max_probability",
    "saturation",
    "jacobian_norm",
    "jacobian_norm_median",
)
SATURATION_THRESHOLD = 0.99
REFERENCE_ROWS = 50_000


def entropy(p: np.ndarray) -> np.ndarray:
    """Return the Shannon entropy in nats along the last axis, with 0 log 0 = 0."""
    return -np.sum(p * np.log(np.where(p > 0, p, 1.0)), axis=-1)


def softmax_jacobian_norm(p: np.ndarray) -> np.ndarray:
    r"""Return :math:`\|\mathrm{diag}(p) - p p^\top\|_F` along the last axis.

    The squared norm is ``sum_i p_i^2 (1 - p_i)^2 + sum_i p_i^2 (sum_{j != i} p_j^2)``.
    For the largest probability both differences are evaluated as sums over the other
    entries, which avoids cancellation when ``p`` is nearly one-hot.
    """
    p = -np.sort(-p, axis=-1)
    complement = 1.0 - p
    complement[..., 0] = p[..., 1:].sum(axis=-1)
    squares = p**2
    other_squares = squares.sum(axis=-1, keepdims=True) - squares
    other_squares[..., 0] = squares[..., 1:].sum(axis=-1)
    return np.sqrt(np.sum(squares * (complement**2 + other_squares), axis=-1))


def weight_metrics(weights: np.ndarray) -> dict[str, float]:
    """Return all metrics that depend on the attention weights ``(queries, keys)``."""
    largest = weights.max(axis=-1)
    jacobian = softmax_jacobian_norm(weights)
    return {
        "entropy": float(entropy(weights).mean()),
        "max_probability": float(largest.mean()),
        "saturation": float((largest >= SATURATION_THRESHOLD).mean()),
        "jacobian_norm": float(jacobian.mean()),
        "jacobian_norm_median": float(np.median(jacobian)),
    }


def run_replicate(
    d_k: int, n_queries: int, n_keys: int, rng: np.random.Generator
) -> dict[str, dict[str, float]]:
    """Evaluate both variants on one shared draw of queries and keys."""
    query = rng.standard_normal((n_queries, d_k))
    key = rng.standard_normal((n_keys, d_k))
    results = {}
    for variant, scale in (("scaled", None), ("unscaled", 1.0)):
        scores = dot_product_scores(query, key, scale=scale)
        weights = scaled_dot_product_attention(query, key, key, scale=scale).weights
        results[variant] = {
            "score_variance": float(scores.var(ddof=1)),
            **weight_metrics(weights),
        }
    return results


def gaussian_reference(
    variance: float, n_keys: int, rng: np.random.Generator
) -> dict[str, float]:
    """Return the metrics for i.i.d. ``N(0, variance)`` logits."""
    logits = np.sqrt(variance) * rng.standard_normal((REFERENCE_ROWS, n_keys))
    return {"score_variance": variance, **weight_metrics(softmax(logits))}


def run_experiment(
    seed: int = 0,
    n_replicates: int = 30,
    n_queries: int = 256,
    n_keys: int = 64,
    key_dimensions: tuple[int, ...] = KEY_DIMENSIONS,
) -> tuple[list[dict], list[dict]]:
    """Run the full experiment and return ``(raw_rows, summary_rows)``."""
    if n_replicates < 2:
        raise ValueError("at least two replicates are needed for a standard deviation")
    data_seed, reference_seed = np.random.SeedSequence(seed).spawn(2)
    raw: list[dict] = []
    summary: list[dict] = []
    streams = zip(
        key_dimensions,
        data_seed.spawn(len(key_dimensions)),
        reference_seed.spawn(len(key_dimensions)),
    )
    for d_k, d_seed, r_seed in streams:
        replicates = [
            run_replicate(d_k, n_queries, n_keys, np.random.default_rng(child))
            for child in d_seed.spawn(n_replicates)
        ]
        reference_rng = np.random.default_rng(r_seed)
        for variant, variance in (("scaled", 1.0), ("unscaled", float(d_k))):
            reference = gaussian_reference(variance, n_keys, reference_rng)
            for index, replicate in enumerate(replicates):
                raw.append(
                    {"d_k": d_k, "variant": variant, "replicate": index}
                    | replicate[variant]
                )
            for metric in METRICS:
                values = np.array([r[variant][metric] for r in replicates])
                summary.append(
                    {
                        "d_k": d_k,
                        "variant": variant,
                        "metric": metric,
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)),
                        "reference": reference[metric],
                        "n_replicates": n_replicates,
                        "n_queries": n_queries,
                        "n_keys": n_keys,
                        "seed": seed,
                    }
                )
    return raw, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` to ``path``, keeping ten significant digits of floats."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()}
            )


def print_summary(summary: list[dict]) -> None:
    """Print one ``mean +- std [reference]`` table per metric."""
    cells = {(r["metric"], r["d_k"], r["variant"]): r for r in summary}
    for metric in METRICS:
        print(f"\n{metric}: mean +- std over replicates [reference]")
        print(f"{'d_k':>6}" + "".join(f"{variant:>40}" for variant in VARIANTS))
        for d_k in dict.fromkeys(row["d_k"] for row in summary):
            line = f"{d_k:>6}"
            for variant in VARIANTS:
                r = cells[metric, d_k, variant]
                cell = f"{r['mean']:.4g} +- {r['std']:.2g} [{r['reference']:.4g}]"
                line += f"{cell:>40}"
            print(line)


def main() -> None:
    """Parse the command line, run the experiment and store the results."""
    parser = argparse.ArgumentParser(description="Attention scaling experiment")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--queries", type=int, default=256)
    parser.add_argument("--keys", type=int, default=64)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "results"
    )
    args = parser.parse_args()
    raw, summary = run_experiment(args.seed, args.replicates, args.queries, args.keys)
    write_csv(args.output_dir / "scaling_analysis_raw.csv", raw)
    write_csv(args.output_dir / "scaling_analysis.csv", summary)
    print_summary(summary)
    print(f"\nResults written to {args.output_dir}")


if __name__ == "__main__":
    main()
