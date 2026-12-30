"""Accuracy and state size of online softmax for different block splits.

Logits with several spreads are streamed in random, increasing and decreasing order. An
increasing stream is the worst case for the update: every block raises the maximum and rescales the
sum. For every block size the log-sum-exp is compared with a reference from ``math.fsum``, which
adds without rounding errors, and the probabilities of the second pass with
:func:`attention.softmax`.
The row ``block_size = length`` is the ordinary one-pass evaluation.

Run ``python -m experiments.online_softmax_analysis`` from the repository root.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import (
    online_softmax_init,
    online_softmax_normalize,
    online_softmax_update,
    softmax,
)
from experiments.scaling_analysis import write_csv

SEED = 0
ROWS = 8
LENGTHS = (64, 1024, 16384)
SPREADS = (1.0, 10.0, 1000.0)
ORDERS = ("random", "increasing", "decreasing")
BLOCK_SIZES = (1, 16, 256, 4096)
DTYPES = (np.float16, np.float32, np.float64)
RESULTS = Path(__file__).parent / "results"


def exact_log_sum_exp(row: np.ndarray) -> float:
    """Return the log-sum-exp of a row with exact summation of float64 exponentials."""
    values = row.astype(np.float64)
    peak = float(values.max())
    return peak + math.log(math.fsum(np.exp(values - peak)))


def logits(length: int, spread: float, order: str) -> np.ndarray:
    """Return ``(ROWS, length)`` logits that float16 can represent."""
    rng = np.random.default_rng([SEED, length])
    x = spread * rng.standard_normal((ROWS, length))
    if order != "random":
        x.sort(axis=1)
    return (x[:, ::-1] if order == "decreasing" else x).astype(np.float16)


def analyse(length: int, spread: float, order: str, dtype: type, size: int) -> dict:
    """Stream one set of logits in blocks of ``size`` and return the errors."""
    x = logits(length, spread, order).astype(dtype)
    parts = [slice(start, start + size) for start in range(0, length, size)]
    state, rescaled = online_softmax_init((ROWS,), dtype), 0
    for part in parts:
        state, factor, _ = online_softmax_update(state, x[:, part])
        rescaled += int(np.count_nonzero(factor != 1.0))
    exact = np.array([exact_log_sum_exp(row) for row in x])
    online = np.concatenate([online_softmax_normalize(state, x[:, p]) for p in parts], axis=1)
    error = np.abs(state.log_sum_exp.astype(np.float64) - exact)
    return {
        "dtype": np.dtype(dtype).name,
        "length": length,
        "spread": spread,
        "order": order,
        "block_size": size,
        "rescaled_fraction": rescaled / (ROWS * len(parts)),
        "log_sum_exp_max_absolute": float(error.max()),
        "log_sum_exp_max_relative": float((error / np.abs(exact)).max()),
        "probability_max_absolute": float(
            np.abs(online.astype(np.float64) - softmax(x).astype(np.float64)).max()
        ),
        "state_bytes": state.nbytes,
        "logit_bytes": x.nbytes,
    }


def run(lengths: tuple[int, ...] = LENGTHS) -> list[dict]:
    """Analyse the whole grid."""
    return [
        analyse(length, spread, order, dtype, size)
        for dtype, length, spread, order in itertools.product(DTYPES, lengths, SPREADS, ORDERS)
        for size in (*(b for b in BLOCK_SIZES if b < length), length)
    ]


def main() -> None:
    """Run the analysis and store the results."""
    rows = run()
    write_csv(RESULTS / "online_softmax.csv", rows)
    print("dtype   order       log-sum-exp relative: streamed  one pass   probability: streamed")
    for dtype, order in itertools.product(("float16", "float32", "float64"), ORDERS):
        group = [r for r in rows if r["dtype"] == dtype and r["order"] == order]
        streamed = [r for r in group if r["block_size"] < r["length"]]
        single = [r for r in group if r["block_size"] == r["length"]]
        print(
            f"{dtype} {order:>10} "
            f"{max(r['log_sum_exp_max_relative'] for r in streamed):30.1e} "
            f"{max(r['log_sum_exp_max_relative'] for r in single):9.1e} "
            f"{max(r['probability_max_absolute'] for r in streamed):15.1e}"
        )


if __name__ == "__main__":
    main()
