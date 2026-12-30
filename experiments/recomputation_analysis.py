"""Cost and accuracy of recomputing attention weights in the backward pass.

Strategies
----------
store           dense attention; the forward pass keeps all weights
recompute       blockwise attention with one block that covers everything: the weights are not kept,
                but recomputed as a whole. The difference to ``store`` is recomputation alone.
blockwise       blockwise attention with blocks of 256: recomputation and tiling
sliding window  local attention with ``w = 128``, causal problems only. It is *not* an evaluation
                strategy for the same function: each query loses access to all keys outside of its
                window. ``context_difference`` measures the change of the output.

The first three compute the same function, and their ``context_difference`` is rounding.

Saturation
----------
The second table scales the queries until the softmax becomes one-hot. The recomputation-based
backward pass subtracts ``Y_t . G_t`` from ``V_s . G_t``. If ``Y_t`` is almost equal to one value,
the exact difference is tiny and the computed one is dominated by rounding, whereas the dense
backward pass shifts by the largest entry first. The reference is the dense float64 result.

``shifted`` is a blockwise evaluation of the same gradient that is not part of the package. It knows
the key ``m`` with the largest weight of every query, takes ``(V_s - V_m) . G_t`` instead of
``V_s . G_t`` and computes the mean of these differences in a separate pass over the keys. It tests
whether the subtraction is the only cause of the error.

Run ``python -m experiments.recomputation_analysis`` from the repository root.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import causal_mask
from attention.backward import (
    BlockwiseContext,
    blockwise_attention_backward,
    blockwise_attention_forward,
    compare_gradients,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    sliding_window_attention_backward,
    sliding_window_attention_forward,
)
from attention.blockwise import block_probabilities
from benchmarks.complexity import attention_cost
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_memory
from experiments.blockwise_memory_scaling import make_passes, operands, repeats_for
from experiments.scaling_analysis import write_csv

SEED = 0
LENGTHS = (256, 512, 1024, 2048, 4096, 8192)
WIDTH, BLOCK, WINDOW = 64, 256, 128
SCALES = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
# Limits of the groups of 1 - max(p).
SATURATION = (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-20)
RESULTS = Path(__file__).parent / "results"


def strategies(length: int, causal: bool) -> dict[str, tuple[Callable, Callable]]:
    """Return ``(forward, backward)`` for every strategy."""
    arrays = operands(length, WIDTH)
    q, k, v, upstream = arrays
    mask = causal_mask(length) if causal else None
    result = {
        "store": make_passes(None, causal, arrays, mask),
        "recompute": make_passes((length, length), causal, arrays, None),
        "blockwise": make_passes((BLOCK, BLOCK), causal, arrays, None),
    }
    if causal:
        result["sliding window"] = (
            lambda: sliding_window_attention_forward(q, k, v, WINDOW, causal=True),
            lambda context: sliding_window_attention_backward(context, upstream),
        )
    return result


def operations(name: str, length: int, causal: bool) -> tuple[int, int]:
    """Return the counted forward and backward operations."""
    if name == "sliding window":
        cost = attention_cost(length, WINDOW, WIDTH, WIDTH)
        return cost.forward_operations, cost.backward_operations
    blocks = {"store": None, "recompute": (length, length), "blockwise": (BLOCK, BLOCK)}[name]
    cost = attention_cost(
        length, length, WIDTH, WIDTH, blocks=blocks, causal=causal and blocks is not None
    )
    return cost.forward_operations, cost.backward_operations


def measure(length: int, causal: bool) -> list[dict]:
    """Measure all strategies on one problem."""
    rows, reference = [], None
    for name, (forward, backward) in strategies(length, causal).items():
        result, context = forward()
        stats = measure_latency(
            {"forward": forward, "backward": lambda: backward(context)},
            warmup=1,
            repeats=repeats_for(length),
        )
        gradients = backward(context)
        saved = context.nbytes
        actual = (result.output, *gradients[:3])
        reference = reference or actual
        errors = [compare_gradients(a, r).normalized for a, r in zip(actual, reference)]
        difference = np.linalg.norm(result.output - reference[0]) / np.linalg.norm(reference[0])
        del result, context, gradients

        def step() -> object:
            _, context = forward()
            return backward(context)

        counted = operations(name, length, causal)
        rows.append(
            {
                "length": length,
                "causal": causal,
                "strategy": name,
                "saved_bytes": saved,
                "step_peak_bytes": measure_memory(step)[1].peak,
                "forward_median_s": stats["forward"].median,
                "backward_median_s": stats["backward"].median,
                "backward_std_s": stats["backward"].std,
                "theory_forward_operations": counted[0],
                "theory_backward_operations": counted[1],
                "context_difference": float(difference),
                "gradient_normalized_error": max(errors[1:]) if name != "sliding window" else "",
            }
        )
    base = rows[0]
    for row in rows:
        for ratio, column in (
            ("saved_ratio", "saved_bytes"),
            ("peak_ratio", "step_peak_bytes"),
            ("backward_latency_ratio", "backward_median_s"),
            ("backward_operation_ratio", "theory_backward_operations"),
        ):
            row[ratio] = row[column] / base[column]
        row["step_latency_ratio"] = (row["forward_median_s"] + row["backward_median_s"]) / (
            base["forward_median_s"] + base["backward_median_s"]
        )
    return rows


def shifted_query_gradient(
    context: BlockwiseContext, upstream: np.ndarray, largest: np.ndarray
) -> np.ndarray:
    """Return ``dL/dQ`` with values shifted by that of the key ``largest`` ``(..., T)``."""
    plan = context.plan
    gradient = np.zeros_like(plan.query)
    for rows in plan.query_blocks():
        g = upstream[..., rows, :]
        reference = np.take_along_axis(plan.value, largest[..., rows, np.newaxis], axis=-2)
        reference = reference[..., np.newaxis, :]

        def blocks():
            for columns, excluded in plan.key_blocks(rows):
                p = block_probabilities(plan, context.state, rows, columns, excluded)
                differences = plan.value[..., np.newaxis, columns, :] - reference
                yield columns, p, np.einsum("...tsd,...td->...ts", differences, g)

        mean = sum((p * u).sum(axis=-1, keepdims=True) for _, p, u in blocks())
        for columns, p, u in blocks():
            gradient[..., rows, :] += plan.factor * (p * (u - mean)) @ plan.key[..., columns, :]
    return gradient


def saturation_rows(
    length: int = 256, scales: tuple[float, ...] = SCALES
) -> list[dict]:
    """Return the relative error of ``dL/dQ_t`` per query, grouped by the saturation of the row.

    The rows of all scales are pooled. A norm over all queries would hide the effect, because it is
    dominated by the queries whose weights are not saturated.
    """
    rng = np.random.default_rng([SEED, 1])
    operands64 = rng.standard_normal((4, 8, length, 16), dtype=np.float32).astype(np.float64)
    pooled: dict[str, list[np.ndarray]] = {}
    for scale in scales:
        gradients = {}
        for dtype in (np.float64, np.float32):
            *qkv, upstream = (a.astype(dtype) for a in operands64)
            result, context = scaled_dot_product_attention_forward(*qkv, scale=scale / 4)
            name = np.dtype(dtype).name
            gradients[f"dense_{name}"] = scaled_dot_product_attention_backward(
                context, upstream
            ).query
            if dtype == np.float64:
                weights = np.sort(result.weights, axis=-1)
                pooled.setdefault("remainder", []).append(weights[..., :-1].sum(axis=-1).ravel())
            _, context = blockwise_attention_forward(
                *qkv, scale=scale / 4, query_block_size=32, key_block_size=32
            )
            gradients[f"blockwise_{name}"] = blockwise_attention_backward(context, upstream).query
            gradients[f"shifted_{name}"] = shifted_query_gradient(
                context, upstream, result.weights.argmax(axis=-1)
            )
        exact = gradients.pop("dense_float64")
        norm = np.linalg.norm(exact, axis=-1)
        for name, gradient in gradients.items():
            error = np.linalg.norm(gradient - exact, axis=-1)
            np.divide(error, norm, out=error, where=norm > 0)
            pooled.setdefault(name, []).append(error.ravel())
    columns = {name: np.concatenate(parts) for name, parts in pooled.items()}
    remainder = columns.pop("remainder")
    rows = []
    for upper, lower in zip(SATURATION[:-1], SATURATION[1:]):
        selected = (remainder <= upper) & (remainder > lower)
        if not selected.any():
            continue
        rows.append(
            {"remainder_above": lower, "remainder_up_to": upper, "queries": int(selected.sum())}
            | {f"{n}_median_error": float(np.median(e[selected])) for n, e in columns.items()}
        )
    return rows


def main() -> None:
    """Run both experiments and store the results."""
    rows = [r for causal in (False, True) for n in LENGTHS for r in measure(n, causal)]
    write_csv(RESULTS / "recomputation.csv", rows)
    write_csv(RESULTS / "recomputation_environment.csv", [environment()])
    saturation = saturation_rows()
    write_csv(RESULTS / "recomputation_saturation.csv", saturation)
    for r in rows:
        print(
            f"T={r['length']:5d} causal={r['causal']!s:5} {r['strategy']:>14}  "
            f"saved x{r['saved_ratio']:.3f}  peak x{r['peak_ratio']:.3f}  "
            f"backward x{r['backward_latency_ratio']:.2f} (operations "
            f"x{r['backward_operation_ratio']:.2f})  step x{r['step_latency_ratio']:.2f}  "
            f"output difference {r['context_difference']:.1e}"
        )
    print(
        "1 - max p         queries  "
        "relative error of dQ_t: float32 dense, blockwise, shifted; float64 blockwise, shifted"
    )
    for r in saturation:
        print(
            f"{r['remainder_above']:.0e} .. {r['remainder_up_to']:.0e} {r['queries']:7d} "
            f"{r['dense_float32_median_error']:28.1e} {r['blockwise_float32_median_error']:9.1e} "
            f"{r['shifted_float32_median_error']:9.1e} "
            f"{r['blockwise_float64_median_error']:9.1e} {r['shifted_float64_median_error']:9.1e}"
        )


if __name__ == "__main__":
    main()
