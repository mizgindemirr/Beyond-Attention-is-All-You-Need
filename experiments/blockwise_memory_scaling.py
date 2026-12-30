"""Memory and latency of dense and blockwise attention as functions of the sequence length.

One attention function (one head, batch size one, float32, standard normal operands) is
evaluated forward with context and backward. Projections are excluded, because they are identical
for both. All memory numbers are allocations on top of the operands:

* ``forward_peak_bytes`` and ``backward_peak_bytes`` are measured with ``tracemalloc``, which
  records the buffers of NumPy, in calls separate from the timed ones;
* ``saved_bytes`` is the size of the context, operands included, as reported by the arrays;
* columns starting with ``theory_`` come from ``benchmarks.complexity.attention_cost``.

Dense causal attention needs a dense mask, listed in ``mask_bytes`` and not part of the peaks.

The full product of all lengths, widths and block sizes is not evaluated: lengths are varied for one
width, widths for one length. A configuration whose theoretical total exceeds ``MEMORY_BUDGET``
is not run and recorded in ``blockwise_excluded.csv``.

Run ``python -m experiments.blockwise_memory_scaling`` from the repository root.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import causal_mask
from attention.backward import (
    blockwise_attention_backward,
    blockwise_attention_forward,
    compare_gradients,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from benchmarks.complexity import attention_cost
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_memory
from experiments.scaling_analysis import write_csv
from experiments.sliding_window_analysis import exponent

SEED = 0
LENGTHS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
WIDTHS = (32, 64, 128, 256)
WIDTH, WIDTH_LENGTH = 64, 2048
BLOCKS = ((64, 64), (128, 128), (256, 256), (512, 512))
LONG, LONG_BLOCKS = 16384, ((256, 256),)
MEMORY_BUDGET = 8 * 2**30
RESULTS = Path(__file__).parent / "results"
Blocks = tuple[int, int] | None


def operands(length: int, width: int) -> tuple[np.ndarray, ...]:
    """Return queries, keys, values and the upstream gradient."""
    rng = np.random.default_rng([SEED, length, width])
    return tuple(rng.standard_normal((4, 1, length, width), dtype=np.float32))


def make_passes(
    blocks: Blocks, causal: bool, arrays: tuple[np.ndarray, ...], mask: np.ndarray | None
) -> tuple[Callable, Callable]:
    """Return ``(forward, backward)``; ``backward`` takes the context."""
    q, k, v, upstream = arrays
    if blocks is None:
        return (
            lambda: scaled_dot_product_attention_forward(q, k, v, mask),
            lambda context: scaled_dot_product_attention_backward(context, upstream),
        )
    return (
        lambda: blockwise_attention_forward(
            q, k, v, causal=causal, query_block_size=blocks[0], key_block_size=blocks[1]
        ),
        lambda context: blockwise_attention_backward(context, upstream),
    )


def repeats_for(length: int) -> int:
    """Return the number of repetitions; long sequences vary less between calls."""
    return 20 if length <= 1024 else 7 if length <= 4096 else 3


def measure(length: int, width: int, causal: bool, candidates: list[Blocks]) -> list[dict]:
    """Measure implementations on one problem; ``None`` stands for dense attention."""
    arrays = operands(length, width)
    mask = causal_mask(length) if causal and None in candidates else None
    passes = {b: make_passes(b, causal, arrays, mask) for b in candidates}
    stats = {}
    for blocks, (forward, backward) in passes.items():
        # One implementation at a time, so that not all contexts are alive together.
        context = forward()[1]
        timed = measure_latency(
            {"forward": forward, "backward": lambda: backward(context)},
            warmup=1,
            repeats=repeats_for(length),
        )
        stats[blocks] = timed
        del context
    rows, reference = [], None
    for blocks, (forward, backward) in passes.items():
        (result, context), forward_use = measure_memory(forward)
        gradients, backward_use = measure_memory(lambda: backward(context))
        cost = attention_cost(
            length, length, width, width, blocks=blocks, causal=causal and blocks is not None
        )
        actual = (result.output, *gradients[:3])
        reference = actual if blocks is None else reference
        errors = [compare_gradients(a, r) for a, r in zip(actual, reference or ())]
        timed = stats[blocks]
        total = timed["forward"].median + timed["backward"].median
        rows.append(
            {
                "length": length,
                "d_head": width,
                "causal": causal,
                "implementation": "dense" if blocks is None else "blockwise",
                "query_block": "" if blocks is None else blocks[0],
                "key_block": "" if blocks is None else blocks[1],
                "forward_median_s": timed["forward"].median,
                "forward_std_s": timed["forward"].std,
                "backward_median_s": timed["backward"].median,
                "backward_std_s": timed["backward"].std,
                "repeats": timed["forward"].repeats,
                "tokens_per_s": length / total,
                "forward_peak_bytes": forward_use.peak,
                "backward_peak_bytes": backward_use.peak,
                "saved_bytes": context.nbytes,
                "mask_bytes": mask.nbytes if blocks is None and mask is not None else 0,
                "theory_forward_peak_bytes": cost.forward_peak_bytes,
                "theory_backward_peak_bytes": cost.backward_peak_bytes,
                "theory_saved_bytes": cost.saved_bytes,
                "theory_total_peak_bytes": cost.total_peak_bytes,
                "theory_forward_operations": cost.forward_operations,
                "theory_backward_operations": cost.backward_operations,
                "output_normalized_error": errors[0].normalized if errors else "",
                "gradient_normalized_error": max(e.normalized for e in errors[1:])
                if errors
                else "",
                "gradient_cosine_similarity": min(e.cosine_similarity for e in errors[1:])
                if errors
                else "",
            }
        )
        del result, context, gradients, actual
    return rows


def run(
    lengths: tuple[int, ...] = LENGTHS,
    widths: tuple[int, ...] = WIDTHS,
    budget: int = MEMORY_BUDGET,
) -> tuple[list[dict], list[dict]]:
    """Return the measured rows and the excluded configurations."""
    configurations = [(n, WIDTH, causal) for causal in (False, True) for n in lengths]
    if WIDTH_LENGTH in lengths:
        configurations += [(WIDTH_LENGTH, w, False) for w in widths if w != WIDTH]
    rows, excluded = [], []
    for length, width, causal in configurations:
        candidates: list[Blocks] = []
        for blocks in (None, *(LONG_BLOCKS if length >= LONG else BLOCKS)):
            if blocks is not None and max(blocks) > length:
                continue
            needed = attention_cost(length, length, width, width, blocks=blocks).total_peak_bytes
            if needed > budget:
                excluded.append(
                    {
                        "length": length,
                        "d_head": width,
                        "causal": causal,
                        "implementation": "dense" if blocks is None else "blockwise",
                        "theory_total_peak_bytes": needed,
                        "budget_bytes": budget,
                    }
                )
            else:
                candidates.append(blocks)
        rows += measure(length, width, causal, candidates)
    return rows, excluded


def fit_exponents(rows: list[dict], min_length: int = 1024) -> list[dict]:
    """Fit ``y ~ length^a`` for ``length >= min_length`` and every implementation."""
    metrics = (
        "forward_median_s",
        "backward_median_s",
        "forward_peak_bytes",
        "backward_peak_bytes",
        "saved_bytes",
        "theory_forward_operations",
    )
    series: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["d_head"] == WIDTH and row["length"] >= min_length:
            key = (row["causal"], row["implementation"], row["query_block"], row["key_block"])
            series.setdefault(key, []).append(row)
    return [
        dict(zip(("causal", "implementation", "query_block", "key_block"), key))
        | {"points": len(group)}
        | {
            f"exponent_{m}": exponent([r["length"] for r in group], [r[m] for r in group])
            for m in metrics
        }
        for key, group in series.items()
        if len(group) >= 3
    ]


def main() -> None:
    """Run the experiment and store the results."""
    rows, excluded = run()
    write_csv(RESULTS / "blockwise_memory.csv", rows)
    write_csv(RESULTS / "blockwise_memory_exponents.csv", fit_exponents(rows))
    write_csv(RESULTS / "blockwise_memory_environment.csv", [environment()])
    if excluded:
        write_csv(RESULTS / "blockwise_excluded.csv", excluded)
    print(f"{len(rows)} configurations measured, {len(excluded)} excluded")
    for r in rows:
        print(
            f"T={r['length']:6d} d={r['d_head']:3d} causal={r['causal']!s:5} "
            f"{r['implementation']:>9} {r['query_block']!s:>4} "
            f"fwd {1e3 * r['forward_median_s']:8.1f} ms "
            f"{r['forward_peak_bytes'] / 2**20:8.2f} MiB  "
            f"bwd {1e3 * r['backward_median_s']:8.1f} ms "
            f"{r['backward_peak_bytes'] / 2**20:8.2f} MiB  "
            f"saved {r['saved_bytes'] / 2**20:8.2f} MiB"
        )


if __name__ == "__main__":
    main()
