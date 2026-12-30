"""Scaling of full, dense-masked and local sliding-window attention.

For every sequence length, full attention and both sliding-window implementations are
evaluated on the same layer (d_model = 256, 4 heads, float32, batch size one) and the same
standard normal input. Two different comparisons are reported and must not be confused:

implementation_error
    Largest absolute difference between the local and the dense-masked implementation of
    the *same* function. It is caused by rounding.
context_difference
    Relative Frobenius norm of the difference between windowed and full attention. These
    are *different* functions; the value measures the effect of the restricted context.

Run ``python -m experiments.sliding_window_analysis`` from the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import MultiHeadAttention, SlidingWindowAttention
from attention.sliding_window import window_extent
from benchmarks.complexity import layer_cost, window_pairs
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.scaling_analysis import write_csv

LENGTHS = (128, 256, 512, 1024, 2048, 4096)
WINDOWS = (16, 32, 64, 128, 256)
D_MODEL, NUM_HEADS = 256, 4
SEED = 0
RESULTS = Path(__file__).parent / "results"


def run(warmup: int, repeats: int, lengths: tuple[int, ...] = LENGTHS) -> list[dict]:
    """Measure all lengths, windows and implementations for both window types."""
    rows = []
    for causal in (True, False):
        attention = MultiHeadAttention.initialize(
            D_MODEL, NUM_HEADS, np.random.default_rng(SEED), causal=causal
        )
        for length in lengths:
            rng = np.random.default_rng([SEED, length])
            x = rng.standard_normal((1, length, D_MODEL)).astype(np.float32)
            layers = {("full", 0): attention}
            for window in WINDOWS:
                for name, local in (("dense", False), ("local", True)):
                    layers[name, window] = SlidingWindowAttention(attention, window, local)
            stats = measure_latency(
                {k: (lambda layer=layer: layer(x)) for k, layer in layers.items()},
                warmup=warmup,
                repeats=repeats,
            )
            outputs, peaks = {}, {}
            for k, layer in layers.items():
                outputs[k], peaks[k] = measure_peak_memory(lambda: layer(x).output)
            for (name, window), s in stats.items():
                left, right = (length - 1, 0 if causal else length - 1)
                if window:
                    left, right = window_extent(window, causal)
                band = left + 1 + right if name == "local" else length
                cost = layer_cost(D_MODEL, NUM_HEADS, NUM_HEADS, length, band=band)
                full = outputs["full", 0]
                output = outputs[name, window]
                rows.append(
                    {
                        "implementation": name,
                        "causal": causal,
                        "length": length,
                        "window": window or "",
                        "mean_s": s.mean,
                        "median_s": s.median,
                        "std_s": s.std,
                        "p95_s": s.p95,
                        "min_s": s.minimum,
                        "repeats": s.repeats,
                        "tokens_per_s": length / s.median,
                        "measured_peak_bytes": peaks[name, window],
                        "theory_score_bytes": cost.score_bytes,
                        "theory_flops": cost.flops,
                        "admissible_fraction": window_pairs(length, left, right)
                        / length**2,
                        "context_difference": float(
                            np.linalg.norm(output - full) / np.linalg.norm(full)
                        ),
                        "implementation_error": float(
                            np.abs(output - outputs["dense", window]).max()
                        )
                        if name == "local"
                        else "",
                    }
                )
    return rows


def exponent(x: list[float], y: list[float]) -> float:
    """Return the least-squares slope of ``log y`` against ``log x``."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def fit_exponents(rows: list[dict], min_length: int = 512) -> list[dict]:
    """Fit ``cost ~ length^a`` per window and ``cost ~ window^a`` per length.

    The length fits use ``length >= min_length``, where fixed overheads matter less, and
    the window fits all windows. Theoretical operation counts are fitted identically.
    """
    metrics = ("median_s", "measured_peak_bytes", "theory_flops")
    result = []
    series: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["implementation"], row["causal"])
        if row["length"] >= min_length:
            series.setdefault((*key, "length", row["window"]), []).append(row)
        if row["implementation"] != "full":
            series.setdefault((*key, "window", row["length"]), []).append(row)
    for (name, causal, variable, fixed), group in series.items():
        if len(group) < 3:
            continue
        x = [row[variable] for row in group]
        fits = {f"exponent_{m}": exponent(x, [row[m] for row in group]) for m in metrics}
        result.append(
            {
                "implementation": name,
                "causal": causal,
                "variable": variable,
                "fixed_value": fixed,
                "points": len(group),
                **fits,
            }
        )
    return result


def main() -> None:
    """Run the experiment and store the results."""
    parser = argparse.ArgumentParser(description="Sliding-window scaling")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    rows = run(args.warmup, args.repeats)
    write_csv(RESULTS / "sliding_window.csv", rows)
    write_csv(RESULTS / "sliding_window_exponents.csv", fit_exponents(rows))
    write_csv(RESULTS / "sliding_window_environment.csv", [environment()])
    print(f"{len(rows)} configurations measured")


if __name__ == "__main__":
    main()
