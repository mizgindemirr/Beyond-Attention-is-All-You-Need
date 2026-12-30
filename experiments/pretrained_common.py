"""Loading, evaluation and bookkeeping shared by the experiments with pretrained models.

The experiments read the models from the local cache of the Hugging Face Hub and never download.
``python -m experiments.pretrained_common --download`` fetches the pinned revisions (1.8 GB).
Without the flag it writes the description of the models and of the environment.
"""

from __future__ import annotations

import argparse
import platform
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from benchmarks.latency import environment  # isort: skip  (sets the thread count first)
import numpy as np

from attention.analysis.pretrained import MODELS, adapt_attention, attention_modules, load_model
from experiments.scaling_analysis import write_csv

RESULTS = Path(__file__).parent / "results"
TORCH_THREADS = 6
SEED = 2026


def open_model(name: str, dtype: str = "float32") -> tuple[Any, Any]:
    """Load a model of :data:`MODELS` from the local cache."""
    import torch

    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(SEED)
    model, tokenizer = load_model(MODELS[name], dtype=dtype, local_files_only=True)
    return model.requires_grad_(False), tokenizer


def run_models(worker: Callable[[str], Any], description: str | None) -> list[Any]:
    """Evaluate ``worker(name)`` for the models of the command line in separate processes."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    names = parser.parse_args().models
    with ProcessPoolExecutor(len(names), mp_context=get_context("spawn")) as pool:
        return list(pool.map(worker, names))


def save(file: str, parts: Iterable[list[dict]]) -> list[dict]:
    """Concatenate the rows of all models, write them and return them."""
    rows = [row for part in parts for row in part]
    write_csv(RESULTS / file, rows)
    return rows


def rounded(value: float) -> float:
    """Keep six significant digits, more than any statistic of these experiments supports."""
    return float(f"{value:.6g}")


def summary_statistics(values: np.ndarray, prefix: str = "") -> dict[str, float]:
    """Return mean, median and sample standard deviation of independent samples."""
    x = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}mean": rounded(x.mean()),
        f"{prefix}median": rounded(np.median(x)),
        f"{prefix}std": rounded(x.std(ddof=1)),
    }


def stage(layer: int, layers: int) -> str:
    """Name the third of the network that a layer belongs to."""
    return ("early", "middle", "late")[3 * layer // layers]


def describe(name: str) -> list[dict]:
    from transformers import AutoConfig

    model, tokenizer = open_model(name)
    config, card = model.config, MODELS[name]
    stored = AutoConfig.from_pretrained(
        card.repository, revision=card.revision, local_files_only=True
    )
    layer = adapt_attention(model, 0)
    query, key, value, output = layer.projections
    return [
        {
            "model": name,
            "repository": card.repository,
            "revision": card.revision,
            "license": card.license,
            "type": config.model_type,
            "parameters": sum(p.numel() for p in model.parameters()),
            "layers": len(attention_modules(model)),
            "d_model": query.d_in,
            "num_heads": layer.num_heads,
            "num_kv_heads": layer.num_kv_heads,
            "d_k": query.d_out // layer.num_heads,
            "rope_theta": layer.rope_theta or "",
            "qkv_bias": query.bias is not None,
            "output_bias": output.bias is not None,
            "context": config.max_position_embeddings,
            "tokenizer": type(tokenizer).__name__,
            "vocabulary": len(tokenizer),
            "stored_dtype": str(stored.dtype or "float32").removeprefix("torch."),
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch the models")
    if parser.parse_args().download:
        for card in MODELS.values():
            load_model(card)
        return
    for row in save("pretrained_models.csv", [describe(name) for name in MODELS]):
        print(row)
    packages = ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub")
    row = environment() | {package: version(package) for package in packages}
    row |= {"torch_threads": TORCH_THREADS, "machine": platform.machine(), "seed": SEED}
    write_csv(RESULTS / "pretrained_environment.csv", [row])
    print(row)


if __name__ == "__main__":
    main()
