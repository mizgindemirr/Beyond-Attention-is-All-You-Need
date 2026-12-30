"""Training with blockwise instead of dense attention.

The key-value retrieval task of :mod:`experiments.learning_experiment` is trained twice per model
and seed: once with dense and once with blockwise attention (blocks of 4 x 4 for 9 tokens). Data,
initial weights, batches, loss, optimiser, learning rate and number of steps are identical, so
in exact arithmetic both runs would be identical as well. Three comparisons are made:

* the learning curves of the two runs;
* the gradients of both implementations at the *same* weights and batch, every 100 steps of the
  dense run;
* the weights after training, whose difference shows how far rounding errors have been carried on.

Latency and peak memory belong to one training step (forward pass, loss, backward pass). The
sequences are far too short for a memory advantage: with 9 tokens the weights take less space than
queries and values. The table ``blockwise_learning_step.csv`` therefore also contains the same model
on longer random sequences.

Run ``python -m experiments.blockwise_learning`` from the repository root.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import BlockwiseAttention
from attention.backward import compare_gradients
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.layer_parameters import get_parameter_gradients, get_parameters
from experiments.learning_experiment import (
    BATCH,
    BLOCK,
    BLOCKWISE,
    D_MODEL,
    EVALUATE_EVERY,
    PAIRS,
    SEEDS,
    STEPS,
    VALUES,
    build_model,
    loss_and_gradients,
    train,
)
from experiments.scaling_analysis import write_csv

MODELS = ("multi-head", "grouped-query", "multi-query")
STEP_LENGTHS = ((PAIRS + 1, BLOCK), (128, 64), (512, 64), (1024, 64))
RESULTS = Path(__file__).parent / "results"


def run_model(name: str, seed: int, steps: int = STEPS) -> tuple[list[dict], list[dict], dict]:
    """Train one model and record weights and, for dense models, gradient errors."""
    twin, forward, backward = build_model(BLOCKWISE + name.removeprefix(BLOCKWISE), _rng())
    errors, last = [], {}

    def observe(step: int, layer: object, x: np.ndarray, labels: np.ndarray) -> None:
        last["layer"] = layer
        if name.startswith(BLOCKWISE) or (step - 1) % EVALUATE_EVERY:
            return
        _, dense_forward, dense_backward = build_model(name, _rng())
        _, dense = loss_and_gradients(layer, dense_forward, dense_backward, x, labels)
        wrapped = BlockwiseAttention(layer, twin.query_block_size, twin.key_block_size)
        _, blockwise = loss_and_gradients(wrapped, forward, backward, x, labels)
        exact = get_parameter_gradients(dense)
        compared = [
            compare_gradients(g, exact[n]) for n, g in get_parameter_gradients(blockwise).items()
        ]
        errors.append(
            {
                "model": name,
                "seed": seed,
                "step": step,
                "max_absolute": max(e.max_absolute for e in compared),
                "normalized": max(e.normalized for e in compared),
                "cosine_similarity": min(e.cosine_similarity for e in compared),
            }
        )

    curve, _ = train(name, seed, steps=steps, observe=observe)
    return curve, errors, get_parameters(last["layer"])


def _rng() -> np.random.Generator:
    """Return a generator for layers of which only the type is used."""
    return np.random.default_rng(0)


def run(
    seeds: tuple[int, ...] = SEEDS, steps: int = STEPS
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return ``(learning curves, gradient errors, comparison of the final states)``."""
    names = [prefix + name for name in MODELS for prefix in ("", BLOCKWISE)]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        futures = {(n, s): pool.submit(run_model, n, s, steps) for n in names for s in seeds}
        results = {key: future.result() for key, future in futures.items()}
    curves, errors, final = [], [], []
    for name in MODELS:
        for seed in seeds:
            dense, gradient_errors, dense_weights = results[name, seed]
            blockwise, _, blockwise_weights = results[BLOCKWISE + name, seed]
            errors += gradient_errors
            curves += [{"model": BLOCKWISE + name, "seed": seed, **row} for row in blockwise]
            difference = max(
                compare_gradients(blockwise_weights[n], w).normalized
                for n, w in dense_weights.items()
            )
            row = {"model": name, "seed": seed}
            for metric in ("train_loss", "validation_loss", "validation_accuracy"):
                row[f"dense_{metric}"] = dense[-1][metric]
                row[f"blockwise_{metric}"] = blockwise[-1][metric]
                row[f"max_difference_{metric}"] = max(
                    abs(a[metric] - b[metric]) for a, b in zip(dense, blockwise)
                )
            final.append(row | {"weights_normalized_difference": difference})
    return curves, errors, final


def step_rows(
    lengths: tuple[tuple[int, int], ...] = STEP_LENGTHS, repeats: int = 20
) -> list[dict]:
    """Measure one training step for several sequence lengths and block sizes."""
    rows = []
    for length, block in lengths:
        rng = np.random.default_rng(length)
        batch = BATCH if length == PAIRS + 1 else 4
        x = rng.standard_normal((batch, length, D_MODEL))
        labels = rng.integers(VALUES, size=batch)
        functions = {}
        for name in MODELS:
            inner, forward, backward = build_model(name, np.random.default_rng(0))
            functions[name, "dense"] = (inner, forward, backward)
            _, forward, backward = build_model(BLOCKWISE + name, np.random.default_rng(0))
            wrapped = BlockwiseAttention(inner, block, block)
            functions[name, "blockwise"] = (wrapped, forward, backward)
        steps = {
            key: (lambda f=f: loss_and_gradients(*f, x, labels)) for key, f in functions.items()
        }
        stats = measure_latency(steps, repeats=repeats)
        for (name, implementation), step in steps.items():
            rows.append(
                {
                    "model": name,
                    "implementation": implementation,
                    "batch": batch,
                    "length": length,
                    "block_size": block if implementation == "blockwise" else "",
                    "step_median_s": stats[name, implementation].median,
                    "step_std_s": stats[name, implementation].std,
                    "step_peak_bytes": measure_peak_memory(step)[1],
                }
            )
    return rows


def main() -> None:
    """Run the experiment and store the results."""
    curves, errors, final = run()
    write_csv(RESULTS / "blockwise_learning_curves.csv", curves)
    write_csv(RESULTS / "blockwise_learning_gradients.csv", errors)
    write_csv(RESULTS / "blockwise_learning_final.csv", final)
    rows = step_rows()
    write_csv(RESULTS / "blockwise_learning_step.csv", rows)
    write_csv(RESULTS / "blockwise_learning_environment.csv", [environment()])
    for r in final:
        print(
            f"{r['model']:>14} seed {r['seed']}: validation accuracy "
            f"{r['dense_validation_accuracy']:.4f} / {r['blockwise_validation_accuracy']:.4f}  "
            f"largest loss difference {r['max_difference_validation_loss']:.1e}  "
            f"weights {r['weights_normalized_difference']:.1e}"
        )
    print(f"gradients: max normalized error {max(r['normalized'] for r in errors):.1e}")
    for r in rows:
        print(
            f"{r['model']:>14} {r['implementation']:>9} B={r['batch']} T={r['length']:4d}: "
            f"{1e3 * r['step_median_s']:7.2f} ms  {r['step_peak_bytes'] / 2**20:7.2f} MiB"
        )


if __name__ == "__main__":
    main()
