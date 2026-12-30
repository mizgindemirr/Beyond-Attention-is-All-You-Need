"""Memory, latency and accuracy of the ring-buffer cache for sliding-window attention.

Windows
-------
For every window ``w`` a causal multi-head layer decodes single tokens with a wrapped ring buffer.

step         decoding with the ring; the query reads the slots in physical order
contiguous   full attention over a contiguous cache of ``w - 1`` earlier tokens: the same arithmetic
             without a ring. ``step - contiguous`` is the overhead of the ring.
gather       copying the window into chronological order, which the ring avoids
append       storing one token while the ring fills up, after it has filled (every append evicts a
             token), and in a contiguous cache of the same capacity

The outputs of token-by-token and chunked decoding are compared with the local implementation of
sliding-window attention.

Long sequences
--------------
A second table follows both kinds of cache over an increasing number of tokens.

Run ``python -m experiments.sliding_cache_analysis`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import (
    CachedAttention,
    KVCache,
    MultiHeadAttention,
    SlidingKVCache,
    SlidingWindowAttention,
)
from benchmarks.complexity import kv_cache_bytes
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.cache_benchmark import SEED, fill_cache, tokens
from experiments.scaling_analysis import write_csv

D_MODEL, HEADS = 256, 8
WINDOWS = (32, 64, 128, 256, 512, 1024)
SEQUENCE = 2500  # tokens of the comparison with the local implementation
LONG_WINDOW, LONG_LENGTHS = 256, (256, 1024, 4096, 16384, 65536)
REPEATS = 100
RESULTS = Path(__file__).parent / "results"


def make_layer() -> MultiHeadAttention:
    """Return the causal multi-head layer of all measurements."""
    return MultiHeadAttention.initialize(
        D_MODEL, HEADS, np.random.default_rng(SEED), causal=True
    )


def append_all(
    cache: KVCache | SlidingKVCache, key: np.ndarray, value: np.ndarray, reset: bool
) -> None:
    """Append the tokens one by one, to an empty cache if ``reset`` is set."""
    if reset:
        cache.reset()
    for t in range(key.shape[2]):
        cache.append(key[:, :, t : t + 1], value[:, :, t : t + 1])


def decode_all(cached: CachedAttention, x: np.ndarray, chunk: int) -> np.ndarray:
    """Return the outputs of decoding ``x`` in chunks."""
    cache = cached.new_cache(1)
    return np.concatenate(
        [cached.decode(x[:, t : t + chunk], cache).output for t in range(0, x.shape[1], chunk)],
        axis=1,
    )


def measure_window(window: int, sequence: int, repeats: int) -> dict:
    """Return all measurements of one window size."""
    layer = make_layer()
    windowed = SlidingWindowAttention(layer, window)
    ring_layer, full_layer = CachedAttention(windowed), CachedAttention(layer)
    x = tokens(max(sequence, 2 * window), D_MODEL)
    ring, full = ring_layer.new_cache(1), full_layer.new_cache(1, capacity=window)
    fill_cache(ring_layer, x[:, : window + window // 2], ring)
    fill_cache(full_layer, x[:, :window], full)
    token = x[:, -1:]
    spare_ring, spare_full = ring_layer.new_cache(1), full_layer.new_cache(1, capacity=window)
    key, value = full.keys.copy(), full.values.copy()
    append_all(spare_ring, key, value, reset=True)

    def contiguous() -> object:
        full.truncate(window - 1)
        return full_layer.decode(token, full)

    # The oldest token is in the middle of the ring, so the chronological order needs a copy.
    timed = measure_latency({"gather": ring.chronological}, warmup=2, repeats=repeats)
    timed |= measure_latency(
        {"step": lambda: ring_layer.decode(token, ring), "contiguous": contiguous},
        warmup=5,
        repeats=repeats,
    )
    appends = measure_latency(
        {
            "contiguous": lambda: append_all(spare_full, key, value, reset=True),
            "evicting": lambda: append_all(spare_ring, key, value, reset=False),
            "filling": lambda: append_all(spare_ring, key, value, reset=True),
        },
        warmup=2,
        repeats=max(repeats // 5, 5),
    )
    expected = windowed(x[:, :sequence]).output
    single, chunks = (decode_all(ring_layer, x[:, :sequence], n) for n in (1, 100))
    step, reference = timed["step"], timed["contiguous"]
    return {
        "window": window,
        "cache_logical_bytes": ring.nbytes,
        "cache_allocated_bytes": ring.allocated_nbytes,
        "theory_bytes": kv_cache_bytes(window, HEADS, D_MODEL // HEADS, D_MODEL // HEADS),
        "step_mean_s": step.mean,
        "step_median_s": step.median,
        "step_std_s": step.std,
        "step_p95_s": step.p95,
        "contiguous_step_median_s": reference.median,
        "ring_overhead_s": step.median - reference.median,
        "gather_median_s": timed["gather"].median,
        "append_filling_s": appends["filling"].median / window,
        "append_evicting_s": appends["evicting"].median / window,
        "append_contiguous_s": appends["contiguous"].median / window,
        "step_peak_bytes": measure_peak_memory(lambda: ring_layer.decode(token, ring))[1],
        "max_difference_single": float(np.abs(single - expected).max()),
        "max_difference_chunked": float(np.abs(chunks - expected).max()),
        "sequence": sequence,
        "repeats": repeats,
    }


def long_sequences(window: int, lengths: tuple[int, ...], repeats: int) -> list[dict]:
    """Compare ring and full cache at increasing sequence lengths."""
    layer = make_layer()
    candidates = {
        "ring": CachedAttention(SlidingWindowAttention(layer, window)),
        "full": CachedAttention(layer),
    }
    caches = {
        "ring": candidates["ring"].new_cache(1),
        "full": candidates["full"].new_cache(1, capacity=lengths[0], growth_factor=2.0),
    }
    x = tokens(lengths[0], D_MODEL)
    rows = []
    for length in lengths:
        for name, cache in caches.items():
            while cache.position < length:
                fill_cache(candidates[name], x, cache)

        def step(name: str) -> object:
            if name == "full":
                caches[name].truncate(length - 1)
            return candidates[name].decode(x[:, -1:], caches[name])

        timed = measure_latency(
            {name: lambda n=name: step(n) for name in caches}, warmup=3, repeats=repeats
        )
        for name, cache in caches.items():
            stats = timed[name]
            rows.append(
                {
                    "cache": name,
                    "window": window if name == "ring" else "",
                    "tokens": length,
                    "cache_logical_bytes": cache.nbytes,
                    "cache_allocated_bytes": cache.allocated_nbytes,
                    "step_median_s": stats.median,
                    "step_p95_s": stats.p95,
                    "repeats": repeats,
                }
            )
    return rows


def main() -> None:
    """Run both experiments and store the results."""
    rows = [measure_window(w, SEQUENCE, REPEATS) for w in WINDOWS]
    write_csv(RESULTS / "sliding_cache.csv", rows)
    long = long_sequences(LONG_WINDOW, LONG_LENGTHS, REPEATS // 2)
    write_csv(RESULTS / "sliding_cache_long.csv", long)
    write_csv(RESULTS / "sliding_cache_environment.csv", [environment()])
    for r in rows:
        print(
            f"w={r['window']:5d}  {r['cache_allocated_bytes'] / 2**20:5.2f} MiB  "
            f"step {1e6 * r['step_median_s']:6.1f} us, contiguous "
            f"{1e6 * r['contiguous_step_median_s']:6.1f}, gather {1e6 * r['gather_median_s']:6.1f}"
            f"  append filling {1e6 * r['append_filling_s']:5.2f}, evicting "
            f"{1e6 * r['append_evicting_s']:5.2f}, contiguous {1e6 * r['append_contiguous_s']:5.2f}"
            f"  difference {r['max_difference_single']:.1e} {r['max_difference_chunked']:.1e}"
        )
    for r in long:
        print(
            f"{r['tokens']:6d} tokens {r['cache']:>5}  "
            f"logical {r['cache_logical_bytes'] / 2**20:7.2f} MiB  "
            f"allocated {r['cache_allocated_bytes'] / 2**20:7.2f} MiB  "
            f"step {1e6 * r['step_median_s']:8.1f} us"
        )


if __name__ == "__main__":
    main()
