"""Cost of storing tokens one at a time with different allocation strategies.

concatenate    allocate a new array for every token and copy everything, without a cache class
preallocated   :class:`attention.KVCache` with the final capacity
growth 1.5, 2  :class:`attention.KVCache` that starts with 16 slots and grows geometrically
ring           :class:`attention.SlidingKVCache` with 256 slots. It forgets old tokens and is
               therefore not a substitute for the others.

Only the cache is measured, not attention. Three memory quantities are kept apart:

* ``logical_bytes`` and ``allocated_bytes`` are the sizes of the stored tokens and of the buffers;
* ``peak_bytes`` is the largest amount of simultaneously allocated memory (``tracemalloc``);
* ``process_growth_bytes`` is the increase of the peak resident memory of a new process that runs
  nothing else, after a short warm-up. It includes interpreter overhead and omits pages that were
  never written.

``copied_tokens`` counts the *old* tokens that were moved to new buffers.

Run ``python -m experiments.cache_allocation`` from the repository root.
"""

from __future__ import annotations

import gc
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import KVCache, SlidingKVCache
from benchmarks.latency import LatencyStats, environment
from benchmarks.memory import measure_peak_memory, process_peak_memory
from experiments.scaling_analysis import write_csv

SEED = 0
KV_HEADS, WIDTH = 8, 32
LENGTHS = (1024, 4096, 5000)  # doubling 16 slots fits the first two exactly
INITIAL, WINDOW = 16, 256
WARMUP, REPEATS = 1, 5
RESULTS = Path(__file__).parent / "results"


class ConcatenatedCache:
    """The baseline: arrays of exactly the logical size, replaced by every append."""

    def __init__(self) -> None:
        self.keys = np.empty((1, KV_HEADS, 0, WIDTH), np.float32)
        self.values = np.empty((1, KV_HEADS, 0, WIDTH), np.float32)

    @property
    def capacity(self) -> int:
        """Number of tokens; there is no unused memory."""
        return self.keys.shape[2]

    @property
    def nbytes(self) -> int:
        """Bytes of both arrays."""
        return self.keys.nbytes + self.values.nbytes

    allocated_nbytes = nbytes

    def append(self, key: np.ndarray, value: np.ndarray) -> None:
        """Copy all tokens into new arrays."""
        self.keys = np.concatenate((self.keys, key), axis=2)
        self.values = np.concatenate((self.values, value), axis=2)


def make_cache(strategy: str, length: int) -> ConcatenatedCache | KVCache | SlidingKVCache:
    """Return an empty cache."""
    shape = (1, KV_HEADS, WIDTH, WIDTH)
    if strategy == "concatenate":
        return ConcatenatedCache()
    if strategy == "preallocated":
        return KVCache(*shape, capacity=length)
    if strategy == "ring":
        return SlidingKVCache(*shape, window_size=WINDOW)
    return KVCache(*shape, capacity=INITIAL, growth_factor=float(strategy.split()[1]))


STRATEGIES = ("concatenate", "preallocated", "growth 1.5", "growth 2", "ring")


def token() -> tuple[np.ndarray, np.ndarray]:
    """Return the key and the value of one token."""
    rng = np.random.default_rng(SEED)
    return tuple(rng.standard_normal((2, 1, KV_HEADS, 1, WIDTH), dtype=np.float32))


def fill(strategy: str, length: int) -> object:
    """Create a cache and append ``length`` tokens."""
    key, value = token()
    cache = make_cache(strategy, length)
    for _ in range(length):
        cache.append(key, value)
    return cache


def timed_fill(strategy: str, length: int) -> tuple[float, list[float]]:
    """Return the time for creating the cache and that of every append."""
    key, value = token()
    start = time.perf_counter()
    cache = make_cache(strategy, length)
    creation = time.perf_counter() - start
    samples = []
    for _ in range(length):
        start = time.perf_counter()
        cache.append(key, value)
        samples.append(time.perf_counter() - start)
    return creation, samples


def process_growth(strategy: str, length: int) -> int:
    """Return how much filling a cache raises the peak resident memory. Run in a new process."""
    fill(strategy, INITIAL)  # code and library state that is loaded on first use
    gc.collect()
    before = process_peak_memory()
    fill(strategy, length)
    return process_peak_memory() - before


def isolated(function: Callable[..., int], *arguments: object) -> int:
    """Call ``function`` in a new interpreter."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
        return executor.submit(function, *arguments).result()


def copied_tokens(strategy: str, length: int) -> tuple[int, int]:
    """Return the number of reallocations and of old tokens copied by them."""
    if strategy == "concatenate":
        return length, length * (length - 1) // 2
    cache, (key, value) = make_cache(strategy, length), token()
    reallocations = copied = 0
    for _ in range(length):
        stored, capacity = cache.length, cache.capacity
        cache.append(key, value)
        if cache.capacity != capacity:
            reallocations, copied = reallocations + 1, copied + stored
    return reallocations, copied


def run(
    lengths: tuple[int, ...] = LENGTHS, repeats: int = REPEATS, warmup: int = WARMUP
) -> list[dict]:
    """Measure all strategies for all lengths."""
    rows = []
    for length in lengths:
        samples: dict[str, list] = {s: [] for s in STRATEGIES}
        gc.collect()
        for repetition in range(warmup + repeats):
            for strategy in STRATEGIES:
                result = timed_fill(strategy, length)
                if repetition >= warmup:
                    samples[strategy].append(result)
        for strategy in STRATEGIES:
            appends = np.array([s for _, s in samples[strategy]])
            stats = LatencyStats.from_samples(list(appends.ravel()))
            totals = np.array([c + sum(s) for c, s in samples[strategy]])
            cache, peak = measure_peak_memory(lambda: fill(strategy, length))
            reallocations, copied = copied_tokens(strategy, length)
            rows.append(
                {
                    "strategy": strategy,
                    "tokens": length,
                    "total_median_s": float(np.median(totals)),
                    "total_std_s": float(totals.std(ddof=1)),
                    "append_mean_s": stats.mean,
                    "append_median_s": stats.median,
                    "append_std_s": stats.std,
                    "append_p95_s": stats.p95,
                    # The slowest append of a sequence; the median excludes interruptions.
                    "append_worst_s": float(np.median(appends.max(axis=1))),
                    "reallocations": reallocations,
                    "copied_tokens": copied,
                    "logical_bytes": cache.nbytes,
                    "allocated_bytes": cache.allocated_nbytes,
                    "peak_bytes": peak,
                    "process_growth_bytes": isolated(process_growth, strategy, length),
                    "repeats": repeats,
                }
            )
    return rows


def main() -> None:
    """Run the experiment and store the results."""
    rows = run()
    write_csv(RESULTS / "cache_allocation.csv", rows)
    write_csv(RESULTS / "cache_allocation_environment.csv", [environment()])
    for r in rows:
        print(
            f"N={r['tokens']:5d} {r['strategy']:>12}  total {1e3 * r['total_median_s']:8.1f} ms  "
            f"append median {1e6 * r['append_median_s']:7.1f}, p95 {1e6 * r['append_p95_s']:7.1f}, "
            f"worst {1e6 * r['append_worst_s']:7.1f} us  copied {r['copied_tokens']:8d}  MiB: "
            f"logical {r['logical_bytes'] / 2**20:5.2f}, allocated "
            f"{r['allocated_bytes'] / 2**20:5.2f}, peak {r['peak_bytes'] / 2**20:5.2f}, "
            f"process {r['process_growth_bytes'] / 2**20:5.2f}"
        )


if __name__ == "__main__":
    main()
