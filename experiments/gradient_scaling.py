r"""Effect of the factor ``1 / sqrt(d_k)`` on the gradients of attention.

Setup
-----
Queries, keys and values have independent standard normal entries (64 queries, 64 keys,
``d_v = 64``). Scaled and unscaled attention are evaluated and differentiated on the same
arrays. A replicate is an independent draw of all arrays.

Losses
------
linear  ``L = sum(R * Y)`` with independent standard normal ``R``. The upstream gradient
        ``R`` does not depend on the output, so differences between the variants are
        caused by the attention function alone.
squared ``L = sum((Y - Y*)^2) / 2`` with standard normal targets ``Y*``. The upstream gradient
        ``Y - Y*`` depends on the output.

Metrics
-------
grad_*               Frobenius norms of the loss gradients
query_norm_median    median over the queries of ``|dL/dQ_t|``
query_norm_mean      mean over the queries of the same norms
jacobian_norm        mean over the queries of ``|J_t|_F``, a property of the weights alone
jacobian_norm_median median of the same norms
transmission_median  median of ``|dL/dZ_t| / |dL/dP_t|``
gradient_saturation  fraction of queries whose transmission is below 1e-3
entropy              mean entropy of the weights in nats
max_probability      mean of the largest weight of every query
predicted_scores     ``sqrt(d_v sum_t |J_t|_F^2)``

Relation of the two notions: for the linear loss, ``dL/dP = R V^T``. Conditioned on ``V`` this
is not isotropic, but averaged over ``V`` its rows have uncorrelated entries of variance
``d_v``, hence ``E |dL/dZ|_F^2 = d_v sum_t |J_t|_F^2``. The Jacobian norm thus predicts the
score gradient of this loss on average, but not the gradient of the queries, which contains
the additional factor ``s K``.

Run ``python -m experiments.gradient_scaling`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from attention.analysis import (
    gradient_transmission,
    position_norms,
    row_entropy,
    softmax_jacobian_norm,
)
from attention.backward import (
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from experiments.replicates import print_metrics, summarise
from experiments.scaling_analysis import KEY_DIMENSIONS, write_csv

SEED = 0
REPLICATES = 20
QUERIES = KEYS = VALUE_DIMENSION = 64
GRADIENT_SATURATION = 1e-3
RESULTS = Path(__file__).parent / "results"


def attention_gradient_metrics(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, target: np.ndarray, scale: float, loss: str
) -> dict[str, float]:
    """Differentiate one attention call and return all metrics.

    ``target`` is ``R`` for the linear and ``Y*`` for the squared loss.
    """
    result, context = scaled_dot_product_attention_forward(q, k, v, scale=scale)
    upstream = {"linear": target, "squared": result.output - target}[loss]
    g = scaled_dot_product_attention_backward(context, upstream)
    jacobian = softmax_jacobian_norm(result.weights)
    transmission = gradient_transmission(g.scores, g.weights)
    per_query = position_norms(g.query)
    return {
        **{f"grad_{n}": float(np.linalg.norm(a)) for n, a in g._asdict().items()},
        "query_norm_mean": float(per_query.mean()),
        "query_norm_median": float(np.median(per_query)),
        "jacobian_norm": float(jacobian.mean()),
        "jacobian_norm_median": float(np.median(jacobian)),
        "transmission_median": float(np.median(transmission)),
        "gradient_saturation": float((transmission < GRADIENT_SATURATION).mean()),
        "entropy": float(row_entropy(result.weights).mean()),
        "max_probability": float(result.weights.max(axis=-1).mean()),
        "predicted_scores": float(np.sqrt(v.shape[-1] * np.sum(jacobian**2))),
    }


def draw(rng: np.random.Generator, d_k: int) -> tuple[np.ndarray, ...]:
    """Draw queries, keys, values and the target array."""
    return (
        rng.standard_normal((QUERIES, d_k)),
        rng.standard_normal((KEYS, d_k)),
        rng.standard_normal((KEYS, VALUE_DIMENSION)),
        rng.standard_normal((QUERIES, VALUE_DIMENSION)),
    )


def run_experiment(
    replicates: int = REPLICATES, key_dimensions: tuple[int, ...] = KEY_DIMENSIONS
) -> list[dict]:
    """Return the summary rows of all configurations."""
    rows = []
    for d_k in key_dimensions:
        problems = [
            draw(np.random.default_rng([SEED, d_k, r]), d_k) for r in range(replicates)
        ]
        for loss in ("linear", "squared"):
            for variant, scale in (("scaled", d_k**-0.5), ("unscaled", 1.0)):
                samples = [
                    attention_gradient_metrics(*problem, scale, loss)
                    for problem in problems
                ]
                rows += summarise({"d_k": d_k, "loss": loss, "variant": variant}, samples)
    return rows


def main() -> None:
    """Run the experiment and store the results."""
    rows = run_experiment()
    write_csv(RESULTS / "gradient_scaling.csv", rows)
    print_metrics(rows, "d_k", "loss", "variant")


if __name__ == "__main__":
    main()
