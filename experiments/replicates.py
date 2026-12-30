"""Reduction of repeated measurements to means and standard deviations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def summarise(
    configuration: Mapping[str, object], samples: Sequence[Mapping[str, float]]
) -> list[dict]:
    """Return one row per metric with mean and sample deviation over the replicates.

    Every element of ``samples`` holds the metrics of one independent replicate.
    """
    if len(samples) < 2:
        raise ValueError("at least two replicates are needed for a standard deviation")
    rows = []
    for metric in samples[0]:
        values = np.array([sample[metric] for sample in samples], dtype=np.float64)
        rows.append(
            {
                **configuration,
                "metric": metric,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "replicates": len(samples),
            }
        )
    return rows


def print_metrics(rows: Sequence[Mapping[str, object]], *keys: str) -> None:
    """Print ``mean +- std`` of all metrics, one block per configuration."""
    previous = None
    for row in rows:
        configuration = tuple(row[k] for k in keys)
        if configuration != previous:
            print("  ".join(f"{k}={v}" for k, v in zip(keys, configuration)))
            previous = configuration
        print(f"    {row['metric']:<32} {row['mean']:.4g} +- {row['std']:.2g}")
