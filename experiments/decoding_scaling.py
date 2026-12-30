"""Latency and memory of one decoding step against the context length.

A step produces the output of the newest of ``L`` tokens. Methods:

cached                  decode with a cache of ``L - 1`` tokens
cached, blockwise       the same with blocks of 256 keys
last query              no cache; project all keys and values again, evaluate one query
full prefix             no cache; evaluate the whole layer. This is also the cost of prefill.
full prefix, blockwise  the same without the ``L x L`` score matrix

Uncached dense evaluation needs ``O(h L^2)`` memory. Problems whose tensors exceed ``BUDGET`` bytes
in theory are not run and are listed in ``decoding_scaling_excluded.csv``.

``peak_bytes`` are allocations during the step (``tracemalloc``); the cache is allocated before and
listed separately. Exponents are least-squares fits of ``log(cost)`` over ``L >= 1024``.

Run ``python -m experiments.decoding_scaling`` from the repository root.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import BlockwiseAttention, CachedAttention
from benchmarks.complexity import decoding_cost, layer_cost, uncached_step_flops
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.cache_benchmark import fill_cache, make_layer, tokens
from experiments.scaling_analysis import write_csv

D_MODEL, HEADS = 256, 8
LENGTHS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
BLOCK = 256
BUDGET = 8 * 2**30
FIT_FROM = 1024
SLOW = ("full prefix", "full prefix, blockwise")
RESULTS = Path(__file__).parent / "results"


def repeats_for(name: str, length: int) -> int:
    """Return the number of timed calls."""
    if name not in SLOW:
        return 50
    return 20 if length <= 1024 else 7 if length <= 4096 else 3


def steps(length: int) -> tuple[dict[str, Callable[[], object]], dict[str, object]]:
    """Return the function of every method and the caches of the cached ones."""
    layer = make_layer(D_MODEL, HEADS, HEADS)
    blockwise = BlockwiseAttention(layer, BLOCK, BLOCK)
    free = replace(layer, causal=False)
    x = tokens(length, D_MODEL)
    caches = {}

    def cached_step(name: str, evaluated: object) -> Callable[[], object]:
        cached = CachedAttention(evaluated)
        cache = caches[name] = cached.new_cache(1, capacity=length)
        fill_cache(cached, x, cache)

        def step() -> object:
            cache.truncate(length - 1)
            return cached.decode(x[:, -1:], cache).output

        return step

    return {
        "cached": cached_step("cached", layer),
        "cached, blockwise": cached_step("cached, blockwise", blockwise),
        "last query": lambda: free(x[:, -1:], x).output,
        "full prefix": lambda: layer(x).output[:, -1:],
        "full prefix, blockwise": lambda: blockwise(x).output[:, -1:],
    }, caches


def dense_bytes(length: int) -> int:
    """Return the theoretical size of the tensors of the dense layer with its boolean arrays."""
    cost = layer_cost(D_MODEL, HEADS, HEADS, length)
    return cost.peak_bytes + (HEADS + 1) * length**2


def operations(name: str, length: int) -> int:
    """Return the counted operations of dense evaluation; blocks add less than one percent."""
    arguments = (D_MODEL, HEADS, HEADS, length)
    if name.startswith("cached"):
        return decoding_cost(*arguments).flops
    if name == "full prefix, blockwise":  # skips future blocks
        pairs = sum(
            min(BLOCK, length - start) * min(start + BLOCK, length)
            for start in range(0, length, BLOCK)
        )
        cost = layer_cost(*arguments)
        return cost.projection_flops + (cost.attention_flops + cost.softmax_flops) * pairs // (
            length**2
        )
    return uncached_step_flops(*arguments, last_query_only=name == "last query")


def run(
    lengths: tuple[int, ...] = LENGTHS, budget: int = BUDGET
) -> tuple[list[dict], list[dict]]:
    """Return the measurements and the excluded problems."""
    rows, excluded = [], []
    for length in lengths:
        functions, caches = steps(length)
        if dense_bytes(length) > budget:
            del functions["full prefix"]
            excluded.append(
                {
                    "method": "full prefix",
                    "context": length,
                    "theory_bytes": dense_bytes(length),
                    "budget_bytes": budget,
                    "reason": "score matrix exceeds the memory budget",
                }
            )
        timed = {}
        for group in (False, True):  # fast and slow methods need different numbers of calls
            selected = {n: f for n, f in functions.items() if (n in SLOW) == group}
            repeats = repeats_for(next(iter(selected)), length)
            timed |= measure_latency(selected, warmup=1, repeats=repeats)
        reference = functions["full prefix, blockwise"]()
        for name, function in functions.items():
            stats, cache = timed[name], caches.get(name)
            output, peak = measure_peak_memory(function)
            rows.append(
                {
                    "method": name,
                    "context": length,
                    "step_mean_s": stats.mean,
                    "step_median_s": stats.median,
                    "step_std_s": stats.std,
                    "step_p95_s": stats.p95,
                    "peak_bytes": peak,
                    "cache_logical_bytes": 0 if cache is None else cache.nbytes,
                    "theory_operations": operations(name, length),
                    "max_absolute_difference": float(np.abs(output - reference).max()),
                    "repeats": stats.repeats,
                }
            )
    return rows, excluded


def exponents(rows: list[dict], start: int = FIT_FROM) -> list[dict]:
    """Fit ``cost = c * L^a`` for every method."""
    result = []
    for name in dict.fromkeys(r["method"] for r in rows):
        selected = [r for r in rows if r["method"] == name and r["context"] >= start]
        x = np.log([r["context"] for r in selected])
        fits = {
            f"exponent_{column}": float(np.polyfit(x, np.log([r[column] for r in selected]), 1)[0])
            for column in ("step_median_s", "peak_bytes", "theory_operations")
        }
        result.append({"method": name, "points": len(selected)} | fits)
    return result


def main() -> None:
    """Run the experiment and store the results."""
    rows, excluded = run()
    write_csv(RESULTS / "decoding_scaling.csv", rows)
    write_csv(RESULTS / "decoding_scaling_exponents.csv", exponents(rows))
    if excluded:
        write_csv(RESULTS / "decoding_scaling_excluded.csv", excluded)
    write_csv(RESULTS / "decoding_scaling_environment.csv", [environment()])
    for r in rows:
        print(
            f"L={r['context']:6d} {r['method']:>23}  {1e3 * r['step_median_s']:9.3f} ms  "
            f"peak {r['peak_bytes'] / 2**20:9.3f} MiB  cache "
            f"{r['cache_logical_bytes'] / 2**20:6.2f} MiB  "
            f"difference {r['max_absolute_difference']:.1e}"
        )
    for r in (*exponents(rows), *excluded):
        print(r)


if __name__ == "__main__":
    main()
