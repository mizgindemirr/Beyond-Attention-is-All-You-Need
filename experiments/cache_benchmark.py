"""Cached against uncached decoding, and cache size against the number of key/value heads.

Decoding methods
----------------
A layer processes a prompt and then one new token after the other. The inputs are fixed random
vectors, so all methods must return the same outputs.

full prefix    evaluate the whole layer on all tokens so far and keep the last output
last query     evaluate one query, but project the keys and values of all tokens so far again
cached         prefill, then decode single tokens with :class:`attention.CachedAttention`
cached, m=8    the same in chunks of eight tokens. A generating model cannot do this, because the
               next input depends on the previous output; it applies to known tokens.

``last query`` separates the two savings of a cache: unnecessary queries, which could be omitted
without one, and repeated key/value projections.

A *step* yields one token, or a chunk of eight. Its latency statistics pool all steps of all
repetitions; the context grows during these steps. Peaks are allocations by ``tracemalloc`` during
the prompt or the decoding phase. The cache is allocated before and listed separately.

Architectures
-------------
The second table decodes one token at a fixed context for ``g = h`` (multi-head) down to ``g = 1``
(multi-query). ``cache_read_gb_per_s`` is the logical size of the cache divided by the latency of
the step: what the memory system must deliver at least, not a measured transfer.

Two further tables explain differences between these measurements. ``cache_kernels.csv`` times the
matrix product of ``n`` queries with the keys of one head against ``n`` separate products with one
query. ``cache_warmth.csv`` times a decoding step immediately after the previous one and after
reading ``EVICTION_BYTES`` of unrelated memory, as other layers of a model would do.

Run ``python -m experiments.cache_benchmark`` from the repository root.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import CachedAttention, GroupedQueryAttention, KVCache
from attention.backward import compare_gradients
from benchmarks.complexity import (
    decoding_cost,
    kv_cache_bytes,
    layer_cost,
    uncached_step_flops,
)
from benchmarks.latency import LatencyStats, environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.scaling_analysis import write_csv

SEED = 0
D_MODEL, HEADS = 256, 8
PROMPTS, NEW_TOKENS = (256, 1024), 64
CHUNK = 8
WARMUP, REPEATS = 1, 7
ARCHITECTURE_D_MODEL, ARCHITECTURE_HEADS = 512, 16
KV_HEADS = (16, 8, 4, 2, 1)
CONTEXTS = (1024, 4096, 16384)
ARCHITECTURE_REPEATS = 60
QUERIES = (1, 2, 4, 8, 16)
EVICTION_BYTES = 2**27
RESULTS = Path(__file__).parent / "results"

# A method receives the tokens and the prompt length and returns (output of the prompt, step
# function, number of tokens per step, cache or None).
Method = Callable[[np.ndarray, int], tuple]


def make_layer(
    d_model: int, heads: int, groups: int, dtype: type = np.float32
) -> GroupedQueryAttention:
    """Return a causal layer; ``groups == heads`` is multi-head and one multi-query attention."""
    return GroupedQueryAttention.initialize(
        d_model, heads, groups, np.random.default_rng(SEED), causal=True, dtype=dtype
    )


def tokens(length: int, d_model: int, dtype: type = np.float32) -> np.ndarray:
    """Return random inputs ``(1, length, d_model)``."""
    rng = np.random.default_rng([SEED, 1])
    return rng.standard_normal((1, length, d_model), dtype=np.float32).astype(dtype)


def fill_cache(cached: CachedAttention, x: np.ndarray, cache: KVCache) -> None:
    """Store the keys and values of ``x`` as prefill would, without computing any output."""
    _, key, value = cached.layer._project(x, None)
    shape = (cache.batch_size, cache.num_kv_heads, x.shape[1])
    cache.append(
        key.reshape(*shape, cache.d_k).astype(cache.dtype, copy=False),
        value.reshape(*shape, cache.d_v).astype(cache.dtype, copy=False),
    )


def methods(layer: GroupedQueryAttention) -> dict[str, Method]:
    """Return the decoding methods by name."""
    free = replace(layer, causal=False)  # one query that may see the whole prefix
    cached = CachedAttention(layer)

    def full_prefix(x: np.ndarray, prompt: int) -> tuple:
        return (
            layer(x[:, :prompt]).output,
            lambda t: layer(x[:, : t + 1]).output[:, -1:],
            1,
            None,
        )

    def last_query(x: np.ndarray, prompt: int) -> tuple:
        return (
            layer(x[:, :prompt]).output,
            lambda t: free(x[:, t : t + 1], x[:, : t + 1]).output,
            1,
            None,
        )

    def with_cache(size: int) -> Method:
        def start(x: np.ndarray, prompt: int) -> tuple:
            cache = cached.new_cache(1, capacity=x.shape[1])
            output = cached.prefill(x[:, :prompt], cache).output
            return output, lambda t: cached.decode(x[:, t : t + size], cache).output, size, cache

        return start

    return {
        "full prefix": full_prefix,
        "last query": last_query,
        "cached": with_cache(1),
        f"cached, m={CHUNK}": with_cache(CHUNK),
    }


def generate(method: Method, x: np.ndarray, prompt: int) -> tuple[np.ndarray, float, list, object]:
    """Return all outputs, the latency of the prompt, those of the steps and the cache."""
    begin = time.perf_counter()
    output, step, size, cache = method(x, prompt)
    prefill = time.perf_counter() - begin
    outputs, latencies = [output], []
    for t in range(prompt, x.shape[1], size):
        begin = time.perf_counter()
        output = step(t)
        latencies.append(time.perf_counter() - begin)
        outputs.append(output)
    return np.concatenate(outputs, axis=1), prefill, latencies, cache


def compare_methods(prompt: int, new: int, warmup: int, repeats: int) -> list[dict]:
    """Decode ``new`` tokens after a prompt with every method."""
    layer = make_layer(D_MODEL, HEADS, HEADS)
    x = tokens(prompt + new, D_MODEL)
    exact = make_layer(D_MODEL, HEADS, HEADS, np.float64)(x.astype(np.float64)).output
    dense = layer(x).output
    candidates = methods(layer)
    samples, last = {name: [] for name in candidates}, {}
    for repetition in range(warmup + repeats):
        for name, method in candidates.items():
            output, prefill, steps, cache = generate(method, x, prompt)
            if repetition >= warmup:
                samples[name].append((prefill, steps))
            last[name] = output, cache
    rows = []
    for name, method in candidates.items():
        runs, (output, cache) = samples[name], last[name]
        pooled = LatencyStats.from_samples([s for _, steps in runs for s in steps])
        total = LatencyStats.from_samples([sum(steps) for _, steps in runs])
        state = {}
        prefill_peak = measure_peak_memory(lambda: state.update(s=method(x, prompt)))[1]
        _, step, size, _ = state["s"]

        def decode() -> None:
            for t in range(prompt, x.shape[1], size):
                step(t)

        decode_peak = measure_peak_memory(decode)[1]
        allocated = 0 if cache is None else cache.allocated_nbytes
        rows.append(
            {
                "method": name,
                "prompt": prompt,
                "new_tokens": new,
                "tokens_per_step": size,
                "prefill_median_s": float(np.median([p for p, _ in runs])),
                "first_step_median_s": float(np.median([steps[0] for _, steps in runs])),
                "step_mean_s": pooled.mean,
                "step_median_s": pooled.median,
                "step_std_s": pooled.std,
                "step_p95_s": pooled.p95,
                "decode_total_median_s": total.median,
                "decode_total_std_s": total.std,
                "tokens_per_s": new / total.median,
                "prefill_peak_bytes": prefill_peak - allocated,
                "decode_peak_bytes": decode_peak,
                "cache_logical_bytes": 0 if cache is None else cache.nbytes,
                "cache_allocated_bytes": allocated,
                "max_absolute_difference": float(np.abs(output - dense).max()),
                "normalized_difference": compare_gradients(output, dense).normalized,
                "normalized_error_float64": compare_gradients(
                    output.astype(np.float64), exact
                ).normalized,
                "theory_decode_operations": theory(name, prompt, new),
                "repeats": repeats,
            }
        )
    for row in rows:
        row["speedup"] = rows[0]["decode_total_median_s"] / row["decode_total_median_s"]
        row["operation_ratio"] = (
            rows[0]["theory_decode_operations"] / row["theory_decode_operations"]
        )
    return rows


def theory(name: str, prompt: int, new: int) -> int:
    """Return the counted operations of the decoding phase.

    A chunk of ``m`` tokens is scored against all keys in the cache, future tokens of the chunk
    included, whose scores are masked.
    """
    arguments = (D_MODEL, HEADS, HEADS)
    if name.startswith("cached"):
        size = 1 if name == "cached" else CHUNK
        stops = range(prompt + size, prompt + new + 1, size)
        return sum(size * decoding_cost(*arguments, stop).flops for stop in stops)
    last = name == "last query"
    return sum(
        uncached_step_flops(*arguments, t, last_query_only=last)
        for t in range(prompt + 1, prompt + new + 1)
    )


def compare_architectures(context: int, repeats: int) -> list[dict]:
    """Decode one token at a fixed context for every number of key/value heads."""
    d_model, heads = ARCHITECTURE_D_MODEL, ARCHITECTURE_HEADS
    x = tokens(context, d_model)
    states, functions = {}, {}
    for groups in KV_HEADS:
        cached = CachedAttention(make_layer(d_model, heads, groups))
        cache = cached.new_cache(1, capacity=2 * context)
        fill_cache(cached, x, cache)

        def step(cached: CachedAttention = cached, cache: KVCache = cache) -> object:
            cache.truncate(context - 1)
            return cached.decode(x[:, -1:], cache)

        states[groups], functions[groups] = (cached, cache), step
    timed = measure_latency(functions, warmup=3, repeats=repeats)
    rows = []
    width = d_model // heads
    for groups in KV_HEADS:
        cached, cache = states[groups]
        stats = timed[groups]
        cost = decoding_cost(d_model, heads, groups, context)
        parameters = cached.layer.num_parameters
        assert parameters == layer_cost(d_model, heads, groups, context).parameters
        rows.append(
            {
                "num_heads": heads,
                "num_kv_heads": groups,
                "context": context,
                "parameters": parameters,
                "theory_logical_bytes": kv_cache_bytes(context, groups, width, width),
                "measured_logical_bytes": cache.keys.nbytes + cache.values.nbytes,
                "theory_allocated_bytes": kv_cache_bytes(2 * context, groups, width, width),
                "measured_allocated_bytes": cache.allocated_nbytes,
                "step_mean_s": stats.mean,
                "step_median_s": stats.median,
                "step_std_s": stats.std,
                "step_p95_s": stats.p95,
                "tokens_per_s": 1 / stats.median,
                "theory_operations": cost.flops,
                "cache_read_gb_per_s": cost.cache_bytes_read / stats.median / 1e9,
                "repeats": repeats,
            }
        )
    return rows


def compare_kernels(context: int, repeats: int) -> list[dict]:
    """Time score products ``(n, d_k) x (d_k, L)`` at once and row by row."""
    width = D_MODEL // HEADS
    rng = np.random.default_rng(SEED)
    keys = rng.standard_normal((context, width), dtype=np.float32).T
    functions = {}
    for n in QUERIES:
        query = rng.standard_normal((n, width), dtype=np.float32)
        functions[n, "product"] = lambda query=query: query @ keys
        functions[n, "rows"] = lambda query=query: [row[np.newaxis] @ keys for row in query]
    timed = measure_latency(functions, warmup=5, repeats=repeats)
    return [
        {
            "queries": n,
            "context": context,
            "product_median_s": timed[n, "product"].median,
            "row_by_row_median_s": timed[n, "rows"].median,
            "repeats": repeats,
        }
        for n in QUERIES
    ]


def compare_warmth(context: int, repeats: int) -> dict:
    """Time a decoding step with and without unrelated memory traffic before it."""
    cached = CachedAttention(make_layer(D_MODEL, HEADS, HEADS))
    cache = cached.new_cache(1, capacity=context)
    x = tokens(context, D_MODEL)
    fill_cache(cached, x, cache)
    unrelated = np.ones(EVICTION_BYTES // 8)
    samples = {False: [], True: []}
    for _ in range(repeats):
        for cold in samples:
            for _ in range(2):  # the first step restores the warm state
                cache.truncate(context - 1)
                cached.decode(x[:, -1:], cache)
            if cold:
                unrelated.sum()
            cache.truncate(context - 1)
            start = time.perf_counter()
            cached.decode(x[:, -1:], cache)
            samples[cold].append(time.perf_counter() - start)
    warm, cold = (LatencyStats.from_samples(samples[c]) for c in (False, True))
    return {
        "context": context,
        "cache_logical_bytes": cache.nbytes,
        "warm_median_s": warm.median,
        "warm_p95_s": warm.p95,
        "cold_median_s": cold.median,
        "cold_p95_s": cold.p95,
        "repeats": repeats,
    }


def read_bandwidth(size: int = 2**28) -> float:
    """Return the rate in GB/s at which one thread reads a large array (BLAS dot product)."""
    array = np.ones(size // 4, np.float32)
    stats = measure_latency({"dot": lambda: array @ array}, warmup=2, repeats=10)
    return size / stats["dot"].median / 1e9


def main() -> None:
    """Run both comparisons and store the results."""
    rows = [r for p in PROMPTS for r in compare_methods(p, NEW_TOKENS, WARMUP, REPEATS)]
    write_csv(RESULTS / "cache_decoding.csv", rows)
    architectures = [r for c in CONTEXTS for r in compare_architectures(c, ARCHITECTURE_REPEATS)]
    write_csv(RESULTS / "cache_architectures.csv", architectures)
    kernels = [r for c in CONTEXTS for r in compare_kernels(c, ARCHITECTURE_REPEATS)]
    write_csv(RESULTS / "cache_kernels.csv", kernels)
    warmth = [compare_warmth(c, ARCHITECTURE_REPEATS) for c in CONTEXTS]
    write_csv(RESULTS / "cache_warmth.csv", warmth)
    write_csv(
        RESULTS / "cache_benchmark_environment.csv",
        [environment() | {"read_bandwidth_gb_per_s": read_bandwidth()}],
    )
    for r in rows:
        print(
            f"prompt {r['prompt']:5d} {r['method']:>12}  prefill {1e3 * r['prefill_median_s']:7.2f}"
            f"  step {1e3 * r['step_median_s']:7.3f} (p95 {1e3 * r['step_p95_s']:7.3f}) ms  "
            f"{r['tokens_per_s']:8.0f} tokens/s  x{r['speedup']:6.1f} (operations "
            f"x{r['operation_ratio']:6.1f})  peak {r['decode_peak_bytes'] / 2**20:7.2f} MiB  "
            f"difference {r['max_absolute_difference']:.1e}"
        )
    for r in architectures:
        print(
            f"L={r['context']:6d} g={r['num_kv_heads']:3d}  "
            f"cache {r['measured_logical_bytes'] / 2**20:7.2f} MiB  "
            f"step {1e3 * r['step_median_s']:7.3f} ms  {r['cache_read_gb_per_s']:6.1f} GB/s"
        )
    for r in kernels:
        print(
            f"L={r['context']:6d} {r['queries']:3d} queries  one product "
            f"{1e6 * r['product_median_s']:7.1f} us, row by row "
            f"{1e6 * r['row_by_row_median_s']:7.1f} us"
        )
    for r in warmth:
        print(
            f"L={r['context']:6d}  step warm {1e6 * r['warm_median_s']:7.1f} us, "
            f"cold {1e6 * r['cold_median_s']:7.1f} us"
        )


if __name__ == "__main__":
    main()
