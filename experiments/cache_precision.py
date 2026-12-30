"""Effect of the storage and accumulation precision on cached decoding.

Storage
-------
Parameters and inputs are drawn in float16 and widened exactly, so every configuration receives
identical numbers. A layer computes in one dtype and stores keys and values in the same or in a
narrower one. After a prompt of ``L`` tokens, ``STEPS`` tokens are decoded one at a time and
compared with a float64 layer that uses a float64 cache. Errors are Frobenius norms of the
difference relative to the reference, over independent replicates.

Accumulation
------------
The package accumulates float16 operands in float32. The second table shows why: weights and output
of one query are computed from the same float16 scores and values, adding the terms one by one in
float16, in float32 as the package does, or in float64. For ``flat`` scores all exponentials are
one, so the normaliser of a float16 sum stops at 2048, above which the spacing of float16 numbers
is two.

Run ``python -m experiments.cache_precision`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import (
    BlockwiseAttention,
    CachedAttention,
    GroupedQueryAttention,
    LinearProjection,
    scaled_dot_product_attention,
)
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.scaling_analysis import write_csv

SEED = 0
D_MODEL, HEADS = 256, 8
CONTEXTS = (128, 1024, 4096)
ACCUMULATION_CONTEXTS = (128, 1024, 4096, 16384)
STEPS, REPLICATES, REPEATS = 16, 3, 50
# (dtype of the layer, dtype of the cache); the first one is the reference.
CONFIGURATIONS = (
    ("float64", "float64"),
    ("float64", "float32"),
    ("float64", "float16"),
    ("float32", "float32"),
    ("float32", "float16"),
    ("float16", "float16"),
)
RESULTS = Path(__file__).parent / "results"


def widened(layer: GroupedQueryAttention, dtype: str) -> GroupedQueryAttention:
    """Return the layer with the same parameter values in a wider dtype."""
    maps = (layer.query, layer.key, layer.value, layer.output)
    return GroupedQueryAttention(
        *(LinearProjection(p.weight.astype(dtype)) for p in maps),
        num_heads=layer.num_heads,
        num_kv_heads=layer.num_kv_heads,
        causal=True,
    )


def storage_rows(context: int, replicates: int, repeats: int) -> list[dict]:
    """Measure all configurations at one context length."""
    outputs: dict[tuple, list] = {c: [] for c in CONFIGURATIONS}
    functions, caches = {}, {}
    for replicate in range(replicates):
        rng = np.random.default_rng([SEED, context, replicate])
        half = GroupedQueryAttention.initialize(
            D_MODEL, HEADS, HEADS, rng, causal=True, dtype=np.float16
        )
        x = rng.standard_normal((1, context + STEPS, D_MODEL)).astype(np.float16)
        for configuration in CONFIGURATIONS:
            dtype, storage = configuration
            layer, inputs = widened(half, dtype), x.astype(dtype)
            cached = CachedAttention(layer)
            cache = cached.new_cache(1, capacity=context + STEPS, dtype=storage)
            # Prefill in blocks: the outputs of the prompt are not needed here.
            CachedAttention(BlockwiseAttention(layer)).prefill(inputs[:, :context], cache)
            steps = [
                cached.decode(inputs[:, [t]], cache).output for t in range(context, x.shape[1])
            ]
            outputs[configuration].append(np.concatenate(steps, axis=1).astype(np.float64))
            if replicate == 0:

                def step(cached=cached, cache=cache, inputs=inputs) -> object:
                    cache.truncate(context)
                    return cached.decode(inputs[:, -1:], cache)

                functions[configuration], caches[configuration] = step, cache
    timed = measure_latency(functions, warmup=3, repeats=repeats)
    rows = []
    for configuration in CONFIGURATIONS:
        pairs = list(zip(outputs[configuration], outputs[CONFIGURATIONS[0]]))
        relative = [np.linalg.norm(a - r) / np.linalg.norm(r) for a, r in pairs]
        stats, cache = timed[configuration], caches[configuration]
        rows.append(
            {
                "layer_dtype": configuration[0],
                "cache_dtype": configuration[1],
                "context": context,
                "cache_logical_bytes": cache.nbytes,
                "relative_error_mean": float(np.mean(relative)),
                "relative_error_max": float(np.max(relative)),
                "max_absolute_error": float(max(np.abs(a - r).max() for a, r in pairs)),
                "step_median_s": stats.median,
                "step_std_s": stats.std,
                "step_p95_s": stats.p95,
                "step_peak_bytes": measure_peak_memory(functions[configuration])[1],
                "replicates": replicates,
                "repeats": repeats,
            }
        )
    return rows


def sequential_attention(
    scores: np.ndarray, values: np.ndarray, dtype: type
) -> tuple[np.ndarray, float]:
    """Attend with one query, rounding every partial sum to ``dtype``; return output and sum."""

    def total(terms: np.ndarray) -> np.ndarray:
        return np.add.accumulate(terms, axis=0, dtype=dtype)[-1]

    exponentials = np.exp((scores - scores.max()).astype(dtype))
    normaliser = total(exponentials)
    weights = exponentials / normaliser
    return total(weights[:, np.newaxis] * values.astype(dtype)), float(normaliser)


def accumulation_rows(contexts: tuple[int, ...] = ACCUMULATION_CONTEXTS) -> list[dict]:
    """Compare the accumulation dtypes for flat and random float16 scores."""
    rows = []
    width = D_MODEL // HEADS
    for context in contexts:
        rng = np.random.default_rng([SEED, context])
        # Values with a non-zero mean, whose average does not vanish for long contexts.
        values = (1 + rng.standard_normal((context, width))).astype(np.float16)
        for name, scores in (
            ("flat", np.zeros(context, np.float16)),
            ("random", rng.standard_normal(context).astype(np.float16)),
        ):
            exact, normaliser = sequential_attention(scores, values, np.float64)
            for dtype in (np.float16, np.float32):
                output, computed = sequential_attention(scores, values, dtype)
                rows.append(
                    {
                        "scores": name,
                        "context": context,
                        "accumulation_dtype": np.dtype(dtype).name,
                        "relative_error": float(
                            np.linalg.norm(output - exact) / np.linalg.norm(exact)
                        ),
                        "normaliser": computed,
                        "exact_normaliser": normaliser,
                    }
                )
            # The package: keys that reproduce the scores, float16 storage and output.
            result = scaled_dot_product_attention(
                np.ones((1, 1), np.float16), scores[:, np.newaxis], values
            )
            rows.append(
                {
                    "scores": name,
                    "context": context,
                    "accumulation_dtype": "float32, rounded (package)",
                    "relative_error": float(
                        np.linalg.norm(result.output[0] - exact) / np.linalg.norm(exact)
                    ),
                    "normaliser": "",
                    "exact_normaliser": normaliser,
                }
            )
    return rows


def main() -> None:
    """Run both experiments and store the results."""
    rows = [r for c in CONTEXTS for r in storage_rows(c, REPLICATES, REPEATS)]
    write_csv(RESULTS / "cache_precision.csv", rows)
    accumulation = accumulation_rows()
    write_csv(RESULTS / "cache_accumulation.csv", accumulation)
    write_csv(RESULTS / "cache_precision_environment.csv", [environment()])
    for r in rows:
        print(
            f"L={r['context']:5d} layer {r['layer_dtype']} cache {r['cache_dtype']}  "
            f"{r['cache_logical_bytes'] / 2**20:6.2f} MiB  relative error "
            f"{r['relative_error_mean']:.1e}  absolute {r['max_absolute_error']:.1e}  "
            f"step {1e3 * r['step_median_s']:6.3f} ms  peak {r['step_peak_bytes'] / 2**20:6.2f} MiB"
        )
    for r in accumulation:
        print(
            f"L={r['context']:5d} {r['scores']:>6} {r['accumulation_dtype']:>26}  "
            f"relative error {r['relative_error']:.1e}  sum {r['normaliser']} "
            f"of {r['exact_normaliser']:.1f}"
        )


if __name__ == "__main__":
    main()
