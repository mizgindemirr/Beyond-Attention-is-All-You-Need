r"""Cost of the manual backward pass compared with the forward pass.

Every layer (``d = 256``, eight heads, float32, batch size one) is measured in three ways:

inference  the layer call
forward    the same computation, keeping the context for the backward pass
backward   the gradients of all inputs and parameters from the stored context

Latency is the median of repeated runs with one BLAS thread. The three calls alternate, so
``inference`` always runs after ``backward`` and ``forward`` after ``inference``. Both perform the
same arithmetic, but ``inference`` is slower for short sequences, probably because of cold
caches. The ratio therefore refers to ``forward``. Peak memory is measured in separate runs with
``tracemalloc``; the context exists before the backward pass and is therefore reported on its
own. Operation counts are theoretical (``benchmarks.complexity``).

Run ``python -m experiments.backward_cost`` from the repository root, on an idle machine.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from benchmarks.complexity import backward_cost, layer_cost
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory

import numpy as np

from attention import GroupedQueryAttention, MultiHeadAttention, SlidingWindowAttention
from attention.backward import (
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
    sliding_window_layer_backward,
    sliding_window_layer_forward,
)
from experiments.scaling_analysis import write_csv

D_MODEL, HEADS, WINDOW = 256, 8, 32
LENGTHS = (64, 256, 1024)
SEED = 0
WARMUP, REPEATS = 3, 30
RESULTS = Path(__file__).parent / "results"


def build(name: str) -> tuple[Callable, Callable, Callable, int, int | None]:
    """Return ``(layer, forward, backward, num_kv_heads, band)`` of a mechanism."""
    rng = np.random.default_rng(SEED)
    if name == "sliding-window (local)":
        layer = SlidingWindowAttention(
            MultiHeadAttention.initialize(D_MODEL, HEADS, rng, causal=True), WINDOW
        )
        functions = sliding_window_layer_forward, sliding_window_layer_backward
        return layer, *functions, HEADS, WINDOW
    if name == "multi-head":
        layer = MultiHeadAttention.initialize(D_MODEL, HEADS, rng)
        functions = multi_head_attention_forward, multi_head_attention_backward
        return layer, *functions, HEADS, None
    groups = {"grouped-query (g=2)": 2, "multi-query": 1}[name]
    layer = GroupedQueryAttention.initialize(D_MODEL, HEADS, groups, rng)
    functions = grouped_query_attention_forward, grouped_query_attention_backward
    return layer, *functions, groups, None


MECHANISMS = (
    "multi-head",
    "grouped-query (g=2)",
    "multi-query",
    "sliding-window (local)",
)


def measure(name: str, length: int, warmup: int, repeats: int) -> dict:
    """Return the row of one mechanism and length."""
    layer, forward, backward, groups, band = build(name)
    rng = np.random.default_rng([SEED, length])
    x, upstream = rng.standard_normal((2, length, D_MODEL)).astype(np.float32)
    _, context = forward(layer, x)
    latency = measure_latency(
        {
            "inference": lambda: layer(x),
            "forward": lambda: forward(layer, x),
            "backward": lambda: backward(context, upstream),
        },
        warmup=warmup,
        repeats=repeats,
    )
    theory = layer_cost(D_MODEL, HEADS, groups, length, band=band)
    theory_backward = backward_cost(D_MODEL, HEADS, groups, length, band=band)
    _, inference_peak = measure_peak_memory(lambda: layer(x))
    _, forward_peak = measure_peak_memory(lambda: forward(layer, x))
    _, backward_peak = measure_peak_memory(lambda: backward(context, upstream))
    row = {"mechanism": name, "length": length}
    for phase, stats in latency.items():
        row[f"{phase}_median_ms"] = 1e3 * stats.median
        row[f"{phase}_std_ms"] = 1e3 * stats.std
    row |= {
        "backward_to_forward": latency["backward"].median / latency["forward"].median,
        "forward_flops": theory.flops,
        "backward_flops": theory_backward.flops,
        "flops_ratio": theory_backward.flops / theory.flops,
        "inference_peak_bytes": inference_peak,
        "forward_peak_bytes": forward_peak,
        "backward_peak_bytes": backward_peak,
        "context_bytes": context.nbytes,
        "theoretical_context_bytes": theory_backward.context_bytes,
        "repeats": repeats,
    }
    return row


def run_experiment(
    lengths: tuple[int, ...] = LENGTHS, warmup: int = WARMUP, repeats: int = REPEATS
) -> list[dict]:
    """Return one row per mechanism and length."""
    return [
        measure(name, length, warmup, repeats) for length in lengths for name in MECHANISMS
    ]


def main() -> None:
    """Run the experiment and store the results."""
    rows = run_experiment()
    write_csv(RESULTS / "backward_cost.csv", rows)
    write_csv(RESULTS / "backward_cost_environment.csv", [environment()])
    for row in rows:
        print(
            f"{row['mechanism']:<24} T={row['length']:<5}"
            f" inference {row['inference_median_ms']:8.3f} ms"
            f"  forward {row['forward_median_ms']:8.3f} ms"
            f"  backward {row['backward_median_ms']:8.3f} ms"
            f"  ratio {row['backward_to_forward']:.2f} (FLOPs {row['flops_ratio']:.2f})"
            f"  context {row['context_bytes'] / 2**20:6.2f} MiB"
            f"  peaks {row['inference_peak_bytes'] / 2**20:6.2f}"
            f" / {row['backward_peak_bytes'] / 2**20:6.2f} MiB"
        )


if __name__ == "__main__":
    main()
