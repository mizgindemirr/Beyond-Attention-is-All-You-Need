r"""Effect of a softmax temperature on attention weights and gradients.

``P = softmax(Q K^T / (tau sqrt(d_k)))`` with ``d_k = 64``, 64 queries and 64 keys. Inputs and the
linear loss are those of ``experiments/gradient_scaling.py``; all temperatures use the same
arrays within a replicate.

Two score gradients must be distinguished. ``grad_scores`` belongs to the input of the
softmax, after division by ``tau``. ``grad_logits = grad_scores / tau`` belongs to the logits
``Q K^T / sqrt(d_k)``, which do not depend on ``tau``, and determines the gradients of queries
and keys. A small ``tau`` amplifies it by ``1 / tau`` and at the same time saturates the softmax.

For ``tau -> infinity`` the weights are uniform, ``J -> (I - 11^T/n) / n``, and the gradients of
queries and keys decay like ``1 / tau``.

Run ``python -m experiments.temperature_analysis`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.gradient_scaling import (
    REPLICATES,
    SEED,
    attention_gradient_metrics,
    draw,
)
from experiments.replicates import print_metrics, summarise
from experiments.scaling_analysis import write_csv

TEMPERATURES = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
KEY_DIMENSION = 64
RESULTS = Path(__file__).parent / "results"


def run_experiment(replicates: int = REPLICATES) -> list[dict]:
    """Return the summary rows of all temperatures."""
    problems = [
        draw(np.random.default_rng([SEED, 1, r]), KEY_DIMENSION) for r in range(replicates)
    ]
    rows = []
    for tau in TEMPERATURES:
        samples = []
        for problem in problems:
            metrics = attention_gradient_metrics(
                *problem, scale=1 / (tau * KEY_DIMENSION**0.5), loss="linear"
            )
            samples.append({**metrics, "grad_logits": metrics["grad_scores"] / tau})
        rows += summarise({"temperature": tau}, samples)
    return rows


def main() -> None:
    """Run the experiment and store the results."""
    rows = run_experiment()
    write_csv(RESULTS / "temperature_analysis.csv", rows)
    print_metrics(rows, "temperature")


if __name__ == "__main__":
    main()
