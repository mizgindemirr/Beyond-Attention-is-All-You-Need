"""Forward error of attention in each dtype against a 50-digit reference.

Inputs are drawn in float16 and widened exactly, so every dtype receives identical
numbers and the error is due to arithmetic and output rounding alone. The reference
evaluates Eq. 1 of Vaswani et al. (2017) with ``decimal`` arithmetic.

Run ``python experiments/numerical_error.py`` after installing the package.
"""

from __future__ import annotations

import csv
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from attention import scaled_dot_product_attention

SEED = 0
TRIALS = 10
T, S, D_K, D_V = 4, 16, 64, 4
DTYPES = (np.float16, np.float32, np.float64)

Matrix = list[list[Decimal]]


def exact_attention(
    query: np.ndarray, key: np.ndarray, value: np.ndarray, scaled: bool
) -> tuple[Matrix, Matrix]:
    """Return ``(output, weights)`` as nested lists of decimals."""
    q, k, v = (
        [[Decimal(float(x)) for x in row] for row in array]
        for array in (query, key, value)
    )
    divisor = Decimal(len(q[0])).sqrt() if scaled else Decimal(1)
    output, weights = [], []
    for q_row in q:
        terms = [
            (sum(a * b for a, b in zip(q_row, k_row)) / divisor).exp() for k_row in k
        ]
        total = sum(terms)
        row = [term / total for term in terms]
        weights.append(row)
        output.append([sum(w * x for w, x in zip(row, column)) for column in zip(*v)])
    return output, weights


def max_error(actual: np.ndarray, exact: Matrix) -> float:
    """Return the largest absolute error, evaluated in decimal arithmetic."""
    pairs = zip(actual.ravel(), (entry for row in exact for entry in row))
    return float(max(abs(Decimal(float(a)) - e) for a, e in pairs))


def main() -> None:
    """Measure the errors, print them and store them as CSV."""
    rng = np.random.default_rng(SEED)
    errors: dict[tuple[str, str, str], float] = {}
    with localcontext() as context:
        context.prec = 50
        for _ in range(TRIALS):
            operands = [
                rng.standard_normal(shape).astype(np.float16)
                for shape in ((T, D_K), (S, D_K), (S, D_V))
            ]
            for variant, scale in (("scaled", None), ("unscaled", 1.0)):
                exact = exact_attention(*operands, scaled=scale is None)
                for dtype in DTYPES:
                    result = scaled_dot_product_attention(
                        *(a.astype(dtype) for a in operands), scale=scale
                    )
                    for quantity, a, e in zip(("output", "weights"), result, exact):
                        cell = (np.dtype(dtype).name, variant, quantity)
                        errors[cell] = max(errors.get(cell, 0.0), max_error(a, e))

    path = Path(__file__).parent / "results" / "numerical_error.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["dtype", "variant", "quantity", "max_abs_error", "in_eps"])
        for (dtype, variant, quantity), error in errors.items():
            in_eps = error / np.finfo(dtype).eps
            writer.writerow([dtype, variant, quantity, f"{error:.3e}", f"{in_eps:.3f}"])
            print(f"{dtype:8} {variant:9} {quantity:8} {error:.3e}  {in_eps:7.3f} eps")


if __name__ == "__main__":
    main()
