"""Cached evaluation of attention layers with pretrained weights.

Layers (``pretrained_decoding.csv``)
------------------------------------
Every layer processes the real hidden states of 96 tokens of two texts. The reference model
evaluates the same tokens in one pass, and once more with its own cache: a prompt of 64 tokens and
then 32 single tokens. Compared with the single pass of the reference are

reference_cached     the reference with its cache, as a scale for the differences
full                 one evaluation of the layer by this package
token_by_token       96 steps from an empty cache
prefill_decode       a prompt of 64 tokens, then 32 steps
chunked              chunks of 10 tokens and a remainder
blockwise_*          the last two with blocks of 48 x 32

``keys`` and ``values`` compare the complete cache contents with those of the reference. Rotary
keys are stored encoded in both. ``wrong_position`` is a negative control: the cache of the second
part starts at position 0 instead of 64, as if the absolute positions had been lost.

Whole model (``pretrained_generation.csv``)
-------------------------------------------
The attention modules of the reference are replaced by the cached layers of this package. Everything
else, including embeddings, normalisation, feed-forward layers and the output layer, remains
PyTorch. 40 tokens are generated greedily. This verifies that small differences do not accumulate
over the layers and steps. It is a correctness test and not a measure of generation performance.

Memory (``pretrained_cache_memory.csv``) and layer latency (``pretrained_layer_latency.csv``)
---------------------------------------------------------------------------------------------
Cache bytes of all layers with real head layouts, next to a hypothetical multi-head layout with
``g = h``. Latencies are those of *one attention layer* in NumPy, on one thread and with batch size
one. They do not contain the rest of the model and are not comparable to an inference engine.

Run ``python -m experiments.pretrained_decoding_validation`` from the repository root. With
``--latency`` it measures the latencies instead, one model at a time; the machine should be idle.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager

from benchmarks.latency import measure_latency  # isort: skip  (sets the thread count first)
import numpy as np

from attention.analysis.pretrained import (
    MODELS,
    adapt_attention,
    attention_modules,
    record_attention,
    trace_arrays,
)
from experiments.pretrained_common import RESULTS, open_model, rounded, run_models, save
from experiments.pretrained_reconstruction import errors
from experiments.prompts import build_tokens
from experiments.scaling_analysis import write_csv

LENGTH, PROMPT = 96, 64
NEW_TOKENS = 40
BLOCKS = (48, 32)
MEMORY_LENGTHS = (128, 1024, 4096)
CONTEXTS = (128, 512, 1000)
SCHEDULES = {
    "token_by_token": [1] * LENGTH,
    "prefill_decode": [PROMPT] + [1] * (LENGTH - PROMPT),
    "chunked": [10] * (LENGTH // 10) + [LENGTH % 10],
}


def evaluate(cached, x: np.ndarray, sizes: list[int], restart: bool = False):
    """Process ``x`` in chunks and return the outputs and the cache."""
    cache = cached.new_cache(len(x), capacity=x.shape[1])
    outputs, start = [], 0
    for size in sizes:
        if restart and start == PROMPT:  # negative control
            keys, values = cache.keys.copy(), cache.values.copy()
            cache = cached.new_cache(len(x), capacity=x.shape[1])
            cache.append(keys, values)
            cache._start = -PROMPT
        outputs.append(cached.decode(x[:, start : start + size], cache).output)
        start += size
    return np.concatenate(outputs, axis=1), cache


def layer_rows(name: str, model, tokens: np.ndarray) -> list[dict]:
    import torch
    from transformers import DynamicCache

    ids = torch.from_numpy(tokens)
    with torch.no_grad():
        with record_attention(model) as traces:
            model(ids, use_cache=False)
        full = {index: trace_arrays(trace) for index, trace in traces.items()}
        reference_cache = DynamicCache(config=model.config)
        parts: dict[int, list] = {index: [] for index in full}
        start = 0
        with record_attention(model) as traces:
            for size in SCHEDULES["prefill_decode"]:
                model(ids[:, start : start + size], cache=reference_cache)
                start += size
                for index, trace in traces.items():
                    parts[index].append(trace.output.numpy())
    rows = []
    for index, reference in full.items():
        layer = adapt_attention(model, index)
        x = reference.inputs

        def add(variant: str, quantity: str, actual: np.ndarray, expected: np.ndarray) -> None:
            measured = errors(actual, expected)
            rows.append(
                {
                    "model": name,
                    "layer": index,
                    "variant": variant,
                    "quantity": quantity,
                    **{k: float(f"{v:.4g}") for k, v in measured.items()},
                }
            )

        add("reference_cached", "output", np.concatenate(parts[index], axis=1), reference.output)
        add("full", "output", layer.forward(x)[0].output, reference.output)
        for variant, sizes in SCHEDULES.items():
            output, cache = evaluate(layer.cached(), x, sizes)
            add(variant, "output", output, reference.output)
            if variant == "prefill_decode":
                stored = reference_cache.layers[index]
                add(variant, "keys", cache.keys, stored.keys.numpy())
                add(variant, "values", cache.values, stored.values.numpy())
            if variant != "token_by_token":
                output, _ = evaluate(layer.cached(*BLOCKS), x, sizes)
                add(f"blockwise_{variant}", "output", output, reference.output)
        if layer.rope_theta is not None:
            output, _ = evaluate(layer.cached(), x, SCHEDULES["prefill_decode"], restart=True)
            add("wrong_position", "output", output[:, PROMPT:], reference.output[:, PROMPT:])
    return rows


@contextmanager
def replaced_attention(model, capacity: int, *blocks: int):
    """Evaluate all attention modules with this package; yields the caches of the layers."""
    import torch

    modules = attention_modules(model)
    caches = []
    for index, module in enumerate(modules):
        cached = adapt_attention(model, index).cached(*blocks)
        cache = cached.new_cache(1, capacity=capacity)
        caches.append(cache)

        def forward(hidden_states, *_, cached=cached, own=cache, **__):
            return torch.from_numpy(cached.decode(hidden_states.numpy(), own).output), None

        module.forward = forward  # shadows the method of the class
    try:
        yield caches
    finally:
        for module in modules:
            del module.forward


def generation_rows(name: str, model, tokenizer) -> list[dict]:
    import torch
    from transformers import DynamicCache

    def generate(prompt, cache) -> tuple[list[int], np.ndarray]:
        tokens, logits, ids = [], [], prompt
        position = 0
        for _ in range(NEW_TOKENS):
            positions = torch.arange(position, position + ids.shape[1])[None]
            options = {} if cache is None else {"cache": cache}
            result = model(ids, position_ids=positions, use_cache=cache is not None, **options)
            position += ids.shape[1]
            logits.append(result.logits[0, -1].numpy().copy())
            tokens.append(int(logits[-1].argmax()))
            ids = torch.tensor([[tokens[-1]]])
        return tokens, np.stack(logits)

    rows = []
    for category in ("natural_language", "source_code", "key_value"):
        prompt = torch.from_numpy(build_tokens(tokenizer, category, PROMPT, [0]))
        with torch.no_grad():
            expected, reference = generate(prompt, DynamicCache(config=model.config))
            for variant, blocks in (("dense", ()), ("blockwise", BLOCKS)):
                with replaced_attention(model, PROMPT + NEW_TOKENS, *blocks):
                    tokens, logits = generate(prompt, None)
                difference = np.abs(logits - reference)
                top = np.sort(reference, axis=-1)
                rows.append(
                    {
                        "model": name,
                        "category": category,
                        "variant": variant,
                        "new_tokens": NEW_TOKENS,
                        "equal_tokens": sum(a == b for a, b in zip(tokens, expected)),
                        "logit_max_absolute": rounded(difference.max()),
                        "logit_relative_l2": errors(logits, reference)["relative_l2"],
                        "smallest_margin": rounded((top[:, -1] - top[:, -2]).min()),
                    }
                )
    return rows


def memory_rows(name: str, model, tokens: np.ndarray) -> list[dict]:
    """Allocate the caches of all layers and compare them with the cache of the reference."""
    import torch
    from transformers import DynamicCache

    layers = len(attention_modules(model))
    layer = adapt_attention(model, 0)
    reference = DynamicCache(config=model.config)
    with torch.no_grad():
        model(torch.from_numpy(tokens[:1]), cache=reference)
    stored = sum(x.keys.nbytes + x.values.nbytes for x in reference.layers)
    rows = []
    for length in (tokens.shape[1], *MEMORY_LENGTHS):
        if length > model.config.max_position_embeddings:
            continue
        cache = layer.cached().new_cache(1, capacity=length)
        d_k = cache.d_k
        cache.append(*(np.zeros((1, cache.num_kv_heads, length, d_k), cache.dtype),) * 2)
        rows.append(
            {
                "model": name,
                "length": length,
                "layers": layers,
                "num_heads": layer.num_heads,
                "num_kv_heads": layer.num_kv_heads,
                "d_k": d_k,
                "logical_bytes": layers * cache.nbytes,
                "allocated_bytes": layers * cache.allocated_nbytes,
                "reference_bytes": stored if length == tokens.shape[1] else "",
                "multi_head_bytes": layers * cache.nbytes * layer.num_heads // layer.num_kv_heads,
                "weight_bytes_float32": sum(4 * p.numel() for p in model.parameters()),
            }
        )
    return rows


def run_model(name: str) -> dict[str, list[dict]]:
    model, tokenizer = open_model(name)
    tokens = np.concatenate(
        [build_tokens(tokenizer, c, LENGTH, [0]) for c in ("natural_language", "source_code")]
    )
    return {
        "decoding": layer_rows(name, model, tokens),
        "generation": generation_rows(name, model, tokenizer),
        "cache_memory": memory_rows(name, model, tokens),
    }


def latency_rows(name: str) -> list[dict]:
    """Time one decoding step of the middle layer with and without a cache."""
    model, tokenizer = open_model(name)
    index = len(attention_modules(model)) // 2
    layer = adapt_attention(model, index)
    rows = []
    for context in CONTEXTS:
        import torch

        tokens = build_tokens(tokenizer, "natural_language", context, [0])
        with torch.no_grad(), record_attention(model, [index]) as traces:
            model(torch.from_numpy(tokens), use_cache=False)
        x = traces[index].inputs.numpy()
        steps = {}
        for variant, blocks in (("cached", ()), ("cached_blockwise", BLOCKS)):
            cached = layer.cached(*blocks)
            cache = cached.new_cache(1, capacity=context)
            cached.prefill(x[:, :-1], cache)

            def step(cached=cached, cache=cache):
                cached.decode(x[:, -1:], cache)
                cache.truncate(context - 1)

            steps[variant] = step
        steps["full"] = lambda: layer.cached().prefill(
            x, layer.cached().new_cache(1, capacity=context)
        )
        for variant, statistics in measure_latency(steps, warmup=3, repeats=30).items():
            rows.append(
                {
                    "model": name,
                    "layer": index,
                    "context": context,
                    "variant": variant,
                    "median_s": statistics.median,
                    "mean_s": statistics.mean,
                    "std_s": statistics.std,
                    "p95_s": statistics.p95,
                    "repeats": statistics.repeats,
                }
            )
    return rows


def main() -> None:
    if "--latency" in sys.argv:
        rows = [row for name in MODELS for row in latency_rows(name)]
        write_csv(RESULTS / "pretrained_layer_latency.csv", rows)
        for row in rows:
            print(*(row[k] for k in ("model", "context", "variant", "median_s", "std_s")))
        return
    parts = run_models(run_model, __doc__)
    rows = {
        file: save(f"pretrained_{file}.csv", (part[file] for part in parts)) for file in parts[0]
    }
    groups: dict[tuple, list[float]] = {}
    for row in rows["decoding"]:
        key = tuple(row[k] for k in ("model", "variant", "quantity"))
        groups.setdefault(key, []).append(row["relative_l2"])
    for key, values in groups.items():
        print(*key, f"relative L2: max {max(values):.1e} median {np.median(values):.1e}")
    for row in rows["generation"] + rows["cache_memory"]:
        print(row)


if __name__ == "__main__":
    main()
