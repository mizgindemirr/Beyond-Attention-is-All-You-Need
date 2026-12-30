"""Influence of the query and key block sizes on latency, memory and accuracy.

Forward and backward pass of blockwise attention (one head, float32, no mask) are measured on
grids of block sizes for several lengths and widths. For every problem the configurations that
no other one beats in both step latency and step peak memory form the *Pareto frontier*.

``recompute_median_s`` is the time for evaluating all blocks of weights once more from the saved
statistics, which is what the backward pass does in addition to the dense one.
``score_block_bytes`` is the size of one block of scores and can be compared with the cache
sizes of the processor. The experiment measures time only, not cache misses.

Run ``python -m experiments.block_size_analysis`` from the repository root.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention.backward import BlockwiseContext, compare_gradients
from attention.blockwise import block_probabilities
from benchmarks.complexity import attention_cost
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_memory
from experiments.blockwise_memory_scaling import make_passes, operands
from experiments.scaling_analysis import write_csv

SMALL, LARGE = (16, 32, 64, 128, 256, 512), (64, 128, 256, 512)
# (length, width, block sizes); the grid is the product of the sizes with themselves.
PROBLEMS = (
    (512, 64, SMALL),
    (2048, 64, SMALL),
    (2048, 256, LARGE),
    (4096, 64, (*LARGE, 1024, 2048)),
)
REPEATS = 7
RESULTS = Path(__file__).parent / "results"


def recompute(context: BlockwiseContext) -> None:
    """Evaluate and discard all blocks of weights."""
    plan = context.plan
    for rows in plan.query_blocks():
        for columns, excluded in plan.key_blocks(rows):
            block_probabilities(plan, context.state, rows, columns, excluded)


def measure(length: int, width: int, sizes: tuple[int, ...], repeats: int) -> list[dict]:
    """Measure one problem for all pairs of block sizes and for dense attention."""
    arrays = operands(length, width)
    configurations = (None, *itertools.product(sizes, sizes))
    passes, contexts, functions = {}, {}, {}
    for blocks in configurations:
        forward, backward = passes[blocks] = make_passes(blocks, False, arrays, None)
        context = contexts[blocks] = forward()[1]
        functions[blocks, "forward"] = forward
        functions[blocks, "backward"] = lambda b=backward, c=context: b(c)
        if blocks is not None:
            functions[blocks, "recompute"] = lambda c=context: recompute(c)
    # All configurations take turns in every repetition, so a disturbance affects one sample of
    # many of them instead of all samples of one.
    timed = measure_latency(functions, warmup=1, repeats=repeats)
    rows, reference = [], None
    for blocks in configurations:
        forward, backward = passes[blocks]
        context = contexts.pop(blocks)
        output = context.weights @ context.value if blocks is None else context.output
        actual = (output, *backward(context)[:3])
        reference = reference or actual
        errors = [compare_gradients(a, r).normalized for a, r in zip(actual, reference)]
        stats = {n: s for (b, n), s in timed.items() if b == blocks}
        del context, output

        def step() -> object:
            _, context = forward()
            return backward(context)

        use = measure_memory(step)[1]
        cost = attention_cost(length, length, width, width, blocks=blocks)
        total = stats["forward"].median + stats["backward"].median
        rows.append(
            {
                "length": length,
                "d_head": width,
                "implementation": "dense" if blocks is None else "blockwise",
                "query_block": "" if blocks is None else blocks[0],
                "key_block": "" if blocks is None else blocks[1],
                "forward_median_s": stats["forward"].median,
                "backward_median_s": stats["backward"].median,
                "recompute_median_s": stats["recompute"].median if blocks else "",
                "step_median_s": total,
                "step_ns_per_pair": 1e9 * total / length**2,
                "step_peak_bytes": use.peak,
                "score_block_bytes": cost.score_bytes,
                "theory_step_operations": cost.forward_operations + cost.backward_operations,
                "output_normalized_error": errors[0],
                "gradient_normalized_error": max(errors[1:]),
                "repeats": repeats,
            }
        )
    mark_pareto(rows)
    return rows


def mark_pareto(rows: list[dict]) -> None:
    """Add ``pareto``: no other row is at least as good in both criteria and better in one."""

    def dominates(a: dict, b: dict) -> bool:
        first = (a["step_median_s"], a["step_peak_bytes"])
        second = (b["step_median_s"], b["step_peak_bytes"])
        return first != second and all(x <= y for x, y in zip(first, second))

    for row in rows:
        row["pareto"] = not any(dominates(other, row) for other in rows)


def run(problems: tuple = PROBLEMS, repeats: int = REPEATS) -> list[dict]:
    """Measure all problems."""
    return [row for problem in problems for row in measure(*problem, repeats)]


def main() -> None:
    """Run the experiment and store the results."""
    rows = run()
    write_csv(RESULTS / "block_size.csv", rows)
    write_csv(RESULTS / "block_size_environment.csv", [environment()])
    for row in sorted(
        (r for r in rows if r["pareto"] or r["implementation"] == "dense"),
        key=lambda r: (r["length"], r["d_head"], r["step_peak_bytes"]),
    ):
        print(
            f"T={row['length']:5d} d={row['d_head']:3d} {row['implementation']:>9} "
            f"{row['query_block']!s:>4} x {row['key_block']!s:>4}  "
            f"{1e3 * row['step_median_s']:8.1f} ms  {row['step_peak_bytes'] / 2**20:8.2f} MiB  "
            f"pareto={row['pareto']}"
        )


if __name__ == "__main__":
    main()
