"""Controlled comparison of multi-head, multi-query and grouped-query attention.

Two parts with different requirements are run separately:

grid
    All valid configurations: theoretical cost, measured KV tensor size, measured peak
    memory and numerical error. None of these depends on timing, so the cells are
    evaluated in parallel processes.
latency
    Wall-clock time, measured in a single process with one BLAS thread. To keep the run
    time reasonable, the sweep covers all model dimensions, head layouts and lengths for
    float32 and batch size one, and varies batch size and dtype around one base cell.

Weights and inputs are drawn as float16 numbers and widened, so that all dtypes evaluate
the same problem and the error of a dtype is due to arithmetic and rounding alone.

Run ``python -m experiments.architecture_comparison grid`` and
``python -m experiments.architecture_comparison latency`` from the repository root.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import (
    GroupedQueryAttention,
    LinearProjection,
    MultiHeadAttention,
    MultiQueryAttention,
    QKVProjection,
)
from benchmarks.complexity import decoding_cost, layer_cost
from benchmarks.latency import environment, measure_latency
from benchmarks.memory import measure_peak_memory
from experiments.scaling_analysis import write_csv

MODEL_DIMENSIONS = (128, 256, 512, 768)
QUERY_HEADS = (4, 8, 16)
KV_HEADS = (1, 2, 4, 8, 16)
LENGTHS = (64, 128, 256, 512, 1024, 2048)
BATCH_SIZES = (1, 4, 8)
DTYPES = ("float16", "float32", "float64")
SEED = 0
RESULTS = Path(__file__).parent / "results"

# Cells whose estimated peak exceeds this limit are excluded and reported.
MEMORY_LIMIT_BYTES = 12 * 2**30
# Cells above this size are evaluated by fewer processes at a time.
LARGE_CELL_BYTES = 2**30
# The loop-free but memory-hungry float64 reference is evaluated up to this length.
MAX_REFERENCE_LENGTH = 512


@dataclass(frozen=True)
class Cell:
    """One configuration of the comparison."""

    d_model: int
    num_heads: int
    num_kv_heads: int
    length: int
    batch: int
    dtype: str

    @property
    def architecture(self) -> str:
        """``mha`` for ``g = h``, ``mqa`` for ``g = 1`` and ``gqa`` otherwise."""
        if self.num_kv_heads == self.num_heads:
            return "mha"
        return "mqa" if self.num_kv_heads == 1 else "gqa"

    def describe(self) -> dict:
        """Return the configuration as CSV columns."""
        return {"architecture": self.architecture, **asdict(self)}


def head_layouts() -> tuple[list[tuple[int, int]], list[dict]]:
    """Split all head combinations into valid layouts and excluded rows."""
    valid, excluded = [], []
    for h, g in product(QUERY_HEADS, KV_HEADS):
        if h % g == 0:
            valid.append((h, g))
        else:
            reason = "num_kv_heads does not divide num_heads"
            excluded.append({"num_heads": h, "num_kv_heads": g, "reason": reason})
    return valid, excluded


Layer = MultiHeadAttention | MultiQueryAttention | GroupedQueryAttention


def build_layer(cell: Cell) -> Layer:
    """Create the layer of the architecture with weights shared across dtypes."""
    rng = np.random.default_rng([SEED, cell.d_model, cell.num_heads, cell.num_kv_heads])
    base = GroupedQueryAttention.initialize(
        cell.d_model, cell.num_heads, cell.num_kv_heads, rng, dtype=np.float16
    )
    query, key, value, output = (
        LinearProjection(p.weight.astype(cell.dtype))
        for p in (base.query, base.key, base.value, base.output)
    )
    if cell.architecture == "mha":
        return MultiHeadAttention(QKVProjection(query, key, value), output, cell.num_heads)
    if cell.architecture == "mqa":
        return MultiQueryAttention(query, key, value, output, cell.num_heads)
    return GroupedQueryAttention(
        query, key, value, output, cell.num_heads, cell.num_kv_heads
    )


def build_input(cell: Cell) -> np.ndarray:
    """Return standard normal input that is identical for all architectures."""
    rng = np.random.default_rng([SEED, cell.d_model, cell.length, cell.batch])
    shape = (cell.batch, cell.length, cell.d_model)
    return rng.standard_normal(shape).astype(np.float16).astype(cell.dtype)


def kv_tensor_bytes(layer: Layer, x: np.ndarray) -> int:
    """Return the size of the key and value tensors the layer actually creates."""
    p = layer.projection if isinstance(layer, MultiHeadAttention) else layer
    return p.key(x).nbytes + p.value(x).nbytes


def replicated_reference(layer: Layer, cell: Cell, x: np.ndarray) -> np.ndarray:
    """Evaluate the layer with physically replicated KV heads and textbook softmax."""
    if isinstance(layer, MultiHeadAttention):
        p, output = layer.projection, layer.output_projection
    else:
        p, output = layer, layer.output
    h, g = cell.num_heads, cell.num_kv_heads
    q = (x @ p.query.weight).reshape(cell.batch, cell.length, h, -1)
    k, v = (
        np.repeat((x @ m.weight).reshape(cell.batch, cell.length, g, -1), h // g, axis=2)
        for m in (p.key, p.value)
    )
    exponentials = np.exp(np.einsum("bthd,bshd->bhts", q, k) / math.sqrt(q.shape[-1]))
    weights = exponentials / exponentials.sum(axis=-1, keepdims=True)
    heads = np.einsum("bhts,bshd->bthd", weights, v)
    return heads.reshape(cell.batch, cell.length, -1) @ output.weight


def evaluate_cells(cells: tuple[Cell, ...]) -> list[dict]:
    """Evaluate one configuration in all dtypes; the last cell must be float64."""
    outputs, rows = {}, []
    for cell in cells:
        layer, x = build_layer(cell), build_input(cell)
        cost = layer_cost(
            cell.d_model,
            cell.num_heads,
            cell.num_kv_heads,
            cell.length,
            cell.batch,
            cell.dtype,
        )
        output, peak = measure_peak_memory(lambda: layer(x).output)
        outputs[cell.dtype] = output
        rows.append(
            {
                **cell.describe(),
                "parameters": cost.parameters,
                "parameter_bytes": cost.parameter_bytes,
                "theory_kv_bytes": cost.kv_bytes,
                "theory_score_bytes": cost.score_bytes,
                "theory_peak_bytes": cost.peak_bytes,
                "theory_flops": cost.flops,
                "measured_parameters": layer.num_parameters,
                "measured_kv_bytes": kv_tensor_bytes(layer, x),
                "measured_peak_bytes": peak,
            }
        )
    exact = outputs["float64"]
    for cell, row in zip(cells, rows):
        reference, compared = exact, "float64"
        if cell.dtype == "float64":
            reference, compared = None, ""
            if cell.length <= MAX_REFERENCE_LENGTH:
                reference = replicated_reference(layer, cell, x)
                compared = "replicated_kv"
        row["error_reference"] = compared
        row["max_abs_error"] = (
            ""
            if reference is None
            else float(np.abs(outputs[cell.dtype].astype(np.float64) - reference).max())
        )
    return rows


def run_grid(workers: int, large_workers: int) -> tuple[list[dict], list[dict]]:
    """Evaluate all valid configurations; return ``(rows, excluded)``."""
    layouts, excluded = head_layouts()
    small, large = [], []
    for d, (h, g), t, b in product(MODEL_DIMENSIONS, layouts, LENGTHS, BATCH_SIZES):
        cells = tuple(Cell(d, h, g, t, b, dtype) for dtype in DTYPES)
        # The measured peak also holds one byte per score for the finiteness check.
        cost = layer_cost(d, h, g, t, b, "float64")
        estimate = cost.peak_bytes + cost.score_bytes // 8
        if estimate > MEMORY_LIMIT_BYTES:
            reason = f"estimated float64 peak of {estimate} bytes exceeds the limit"
            excluded.append(
                {"num_heads": h, "num_kv_heads": g, "reason": f"{reason}: {cells[-1]}"}
            )
        else:
            (large if estimate > LARGE_CELL_BYTES else small).append(cells)
    rows = []
    for group, processes in ((small, workers), (large, large_workers)):
        with ProcessPoolExecutor(processes) as pool:
            for result in pool.map(evaluate_cells, group):
                rows.extend(result)
    rows.sort(key=lambda r: [r[k] for k in ("d_model", "num_heads", "num_kv_heads")]
              + [r["length"], r["batch"], DTYPES.index(r["dtype"])])
    return rows, excluded


def latency_groups() -> Iterator[list[Cell]]:
    """Yield groups of cells that differ only in the number of KV heads."""
    layouts, _ = head_layouts()

    def group(d: int, h: int, t: int, b: int, dtype: str) -> list[Cell]:
        return [Cell(d, h, g, t, b, dtype) for heads, g in layouts if heads == h]

    for d, h, t in product(MODEL_DIMENSIONS, QUERY_HEADS, LENGTHS):
        yield group(d, h, t, 1, "float32")
    for h in QUERY_HEADS:
        for batch in BATCH_SIZES[1:]:
            yield group(512, h, 512, batch, "float32")
        for dtype in ("float16", "float64"):
            yield group(512, h, 512, 1, dtype)


def run_latency(warmup: int, repeats: int) -> list[dict]:
    """Measure the latency sweep; architectures of a group are interleaved."""
    rows = []
    for cells in latency_groups():
        x = build_input(cells[0])
        functions: dict[str, Callable[[], object]] = {}
        for cell in cells:
            layer = build_layer(cell)
            functions[str(cell.num_kv_heads)] = lambda layer=layer: layer(x)
        stats = measure_latency(functions, warmup=warmup, repeats=repeats)
        for cell in cells:
            s = stats[str(cell.num_kv_heads)]
            cost = layer_cost(*list(asdict(cell).values()))
            rows.append(
                {
                    **cell.describe(),
                    "mean_s": s.mean,
                    "median_s": s.median,
                    "std_s": s.std,
                    "p95_s": s.p95,
                    "min_s": s.minimum,
                    "warmup": warmup,
                    "repeats": s.repeats,
                    "tokens_per_s": cell.batch * cell.length / s.median,
                    "theory_flops": cost.flops,
                    "gflops_per_s": cost.flops / s.median / 1e9,
                }
            )
    return rows


def decoding_rows() -> Iterable[dict]:
    """Tabulate the theoretical cost of cached decoding."""
    layouts, _ = head_layouts()
    for d, (h, g), t in product(MODEL_DIMENSIONS, layouts, LENGTHS):
        cost = decoding_cost(d, h, g, t)
        cell = Cell(d, h, g, t, 1, "float32")
        yield {
            **cell.describe(),
            "theory_cache_bytes": cost.cache_bytes,
            "theory_cache_bytes_read_per_step": cost.cache_bytes_read,
            "theory_flops_per_step": cost.flops,
        }


def main() -> None:
    """Run one part of the comparison and store its results."""
    parser = argparse.ArgumentParser(description="Compare MHA, MQA and GQA")
    parser.add_argument("part", choices=("grid", "latency"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--large-workers", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.part == "grid":
        rows, excluded = run_grid(args.workers, args.large_workers)
        write_csv(RESULTS / "architecture_grid.csv", rows)
        write_csv(RESULTS / "architecture_excluded.csv", excluded)
        write_csv(RESULTS / "decoding_theory.csv", list(decoding_rows()))
        print(f"{len(rows)} cells evaluated, {len(excluded)} combinations excluded")
    else:
        rows = run_latency(args.warmup, args.repeats)
        write_csv(RESULTS / "architecture_latency.csv", rows)
        write_csv(RESULTS / "architecture_latency_environment.csv", [environment()])
        print(f"{len(rows)} cells timed")


if __name__ == "__main__":
    main()
