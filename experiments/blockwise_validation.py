"""Numerical agreement of blockwise attention with independent evaluations.

Three references are used:

dense
    The dense forward and backward pass of this package, in the same precision, over a grid of
    lengths, block sizes, masks, precisions and score magnitudes. In addition both
    implementations are compared with the dense float64 result (``*_vs_float64``): blockwise
    evaluation is only as good as dense attention if these two errors are of equal size.
finite differences
    Central differences of the blockwise forward pass in float64 for all inputs and parameters.
pytorch
    Native attention and autograd on the same grid, if PyTorch is installed.

Inputs are rounded to float16 first, so all precisions evaluate the same problem.

Run ``python -m experiments.blockwise_validation`` from the repository root.
"""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import benchmarks  # noqa: F401  (sets the thread count before NumPy is loaded)
import numpy as np

from attention import (
    BlockwiseAttention,
    CrossAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
    SelfAttention,
    causal_mask,
    padding_mask,
)
from attention.backward import (
    blockwise_attention_backward,
    blockwise_attention_forward,
    blockwise_layer_backward,
    blockwise_layer_forward,
    compare_gradients,
    numerical_gradient,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from experiments.gradient_checking import EXACTLY_ZERO, Case, half, layer_case
from experiments.layer_parameters import get_parameters, with_parameters
from experiments.scaling_analysis import write_csv

SEED = 0
SHAPES = ((1, 1), (16, 16), (33, 57), (128, 128), (257, 64), (512, 512))
BLOCKS = ((1, 1), (7, 5), (16, 64), (128, 128), (1024, 1024))
DTYPES = (np.float16, np.float32, np.float64)
SCORE_SCALES = (0.01, 1.0, 10.0)
MASKS = ("none", "causal", "rows and blocks")
D_K, D_V = 16, 8
FINITE_DIFFERENCE_BLOCKS = ((1, 1), (2, 3), (4, 5), (64, 64))
RESULTS = Path(__file__).parent / "results"


def build_cases(dtype: type = np.float64, blocks: tuple[int, int] = (2, 3)) -> list[Case]:
    """Return one small problem per wrapped layer type and mask configuration."""
    rng = np.random.default_rng(SEED)
    length, source_length, d_model, d_source, heads = 6, 7, 8, 5, 4
    x = half(rng.standard_normal((2, length, d_model))).astype(dtype)
    source = half(rng.standard_normal((2, source_length, d_source))).astype(dtype)
    valid = padding_mask([6, 2])
    valid[0, :3] = False  # a masked block at the start, and causal queries without keys
    source_valid = padding_mask([7, 3])
    allowed = rng.random((length, source_length)) < 0.7
    allowed[2] = False
    causal = causal_mask(length) & valid[:, np.newaxis, :]
    cross = allowed & source_valid[:, np.newaxis, :]
    options = {"bias": True, "dtype": np.float64}
    layers = {
        "self": (
            SelfAttention.initialize(d_model, 4, 3, rng, causal=True, **options),
            CrossAttention.initialize(d_model, d_source, 4, 3, rng, **options),
            1,
            1,
        )
    }
    for name, cls, extra, kv_heads in (
        ("multi-head", MultiHeadAttention, (), heads),
        ("grouped-query", GroupedQueryAttention, (2,), 2),
        ("multi-query", MultiQueryAttention, (), 1),
    ):
        layers[name] = (
            cls.initialize(d_model, heads, *extra, rng, causal=True, **options),
            cls.initialize(d_model, heads, *extra, rng, d_source=d_source, **options),
            heads,
            kv_heads,
        )
    cases = []
    for name, (inner, inner_cross, num_heads, kv_heads) in layers.items():
        for kind, layer in (("causal, padded", inner), ("cross", inner_cross)):
            parameters = {
                n: half(rng.standard_normal(a.shape) if n.endswith("bias") else a).astype(dtype)
                for n, a in get_parameters(layer).items()
            }
            wrapped = BlockwiseAttention(with_parameters(layer, parameters), *blocks)
            if kind == "cross":
                sequences, mask = {"x": x, "source": source}, cross
                masks = {"key_padding_mask": source_valid, "attention_mask": allowed}
            else:
                sequences, mask, masks = {"x": x}, causal, {"key_padding_mask": valid}
            cases.append(
                layer_case(
                    f"{name} ({kind})",
                    wrapped,
                    blockwise_layer_forward,
                    blockwise_layer_backward,
                    sequences,
                    mask,
                    num_heads,
                    kv_heads,
                    **masks,
                )
            )
    return cases


def finite_difference_rows() -> list[dict]:
    """Compare the backward pass with central differences for every variable."""
    rows = []
    for blocks in FINITE_DIFFERENCE_BLOCKS:
        for case in build_cases(blocks=blocks):
            upstream = case.upstream()
            manual = case.gradients(case.variables, upstream)
            for name, value in case.variables.items():

                def loss(array: np.ndarray, case: Case = case, name: str = name) -> float:
                    output = case.evaluate({**case.variables, name: array})
                    return float(np.sum(upstream * output))

                error = compare_gradients(manual[name], numerical_gradient(loss, value))
                rows.append(
                    {
                        "layer": case.name,
                        "query_block": blocks[0],
                        "key_block": blocks[1],
                        "variable": name,
                        "exactly_zero": name in EXACTLY_ZERO,
                    }
                    | error._asdict()
                )
    return rows


def problem(length: int, source_length: int, scale: float, mask: str) -> tuple:
    """Return operands representable in float16, the upstream gradient and the masks."""
    rng = np.random.default_rng([SEED, length, source_length])
    shapes = ((length, D_K), (source_length, D_K), (source_length, D_V), (length, D_V))
    q, k, v, upstream = (rng.standard_normal((2, *shape)) for shape in shapes)
    q *= scale
    padding = pairs = None
    if mask == "rows and blocks":
        padding = np.ones((2, source_length), bool)
        padding[0, : source_length // 2] = False  # whole blocks, starting with the first
        padding[1, source_length // 3 :] = False
        pairs = np.ones((length, 1), bool)
        pairs[:: max(length // 5, 1)] = False  # whole rows
    return [half(a) for a in (q, k, v, upstream)], padding, pairs


def torch_reference(operands: list, dense_mask: np.ndarray | None) -> dict[str, np.ndarray]:
    """Evaluate native attention and autograd."""
    import torch

    q, k, v = (torch.from_numpy(a.copy()).requires_grad_() for a in operands[:3])
    mask = None if dense_mask is None else torch.from_numpy(dense_mask.copy())
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    output.backward(torch.from_numpy(operands[3].copy()))
    return {
        "output": output.detach().numpy(),
        **{n: a.grad.numpy() for n, a in (("query", q), ("key", k), ("value", v))},
    }


def comparison_rows() -> list[dict]:
    """Compare outputs and gradients over the grid."""
    with_torch = importlib.util.find_spec("torch") is not None
    rows = []
    for (t, s), scale, mask in itertools.product(SHAPES, SCORE_SCALES, MASKS):
        if mask == "causal" and t != s:
            continue
        operands, padding, pairs = problem(t, s, scale, mask)
        dense_mask = causal_mask(t) if mask == "causal" else None
        if pairs is not None:
            dense_mask = pairs & padding[:, np.newaxis, :]
        exact = None
        for dtype in reversed(DTYPES):  # float64 first
            typed = [a.astype(dtype) for a in operands]
            result, context = scaled_dot_product_attention_forward(*typed[:3], dense_mask)
            gradients = scaled_dot_product_attention_backward(context, typed[3])
            dense = {"output": result.output} | {
                n: getattr(gradients, n) for n in ("query", "key", "value")
            }
            exact = dense if exact is None else exact
            native = None
            # PyTorch returns NaN for rows without keys, so these problems are left out.
            if with_torch and dtype != np.float16 and mask != "rows and blocks":
                native = torch_reference(typed, dense_mask)
            for blocks in BLOCKS:
                if blocks == (1, 1) and t * s > 3000:
                    continue  # one Python iteration per pair
                result, context = blockwise_attention_forward(
                    *typed[:3],
                    causal=mask == "causal",
                    key_padding_mask=padding,
                    attention_mask=pairs,
                    query_block_size=blocks[0],
                    key_block_size=blocks[1],
                )
                gradients = blockwise_attention_backward(context, typed[3])
                actual = {"output": result.output} | {
                    n: getattr(gradients, n) for n in ("query", "key", "value")
                }
                for name, array in actual.items():
                    against_dense = compare_gradients(array, dense[name])
                    row = {
                        "query_length": t,
                        "key_length": s,
                        "query_block": blocks[0],
                        "key_block": blocks[1],
                        "dtype": np.dtype(dtype).name,
                        "score_scale": scale,
                        "mask": mask,
                        "quantity": name,
                        "largest_entry": float(np.abs(dense[name]).max()),
                        "max_absolute": against_dense.max_absolute,
                        "normalized": against_dense.normalized,
                        "cosine_similarity": against_dense.cosine_similarity,
                        "blockwise_vs_float64": compare_gradients(array, exact[name]).normalized,
                        "dense_vs_float64": compare_gradients(
                            dense[name], exact[name]
                        ).normalized,
                        "pytorch_max_absolute": "",
                        "pytorch_normalized": "",
                    }
                    if native is not None:
                        error = compare_gradients(array, native[name])
                        row["pytorch_max_absolute"] = error.max_absolute
                        row["pytorch_normalized"] = error.normalized
                    rows.append(row)
    return rows


def main() -> None:
    """Run all comparisons and store the results."""
    differences = finite_difference_rows()
    write_csv(RESULTS / "blockwise_finite_differences.csv", differences)
    rows = comparison_rows()
    write_csv(RESULTS / "blockwise_validation.csv", rows)
    relevant = [r for r in differences if not r["exactly_zero"]]
    print(f"finite differences: max normalized {max(r['normalized'] for r in relevant):.1e}")
    print("dtype    quantity  normalized   lowest cosine  vs float64: blockwise  dense")
    for dtype, name in itertools.product(
        ("float16", "float32", "float64"), ("output", "query", "key", "value")
    ):
        group = [r for r in rows if r["dtype"] == dtype and r["quantity"] == name]
        worst = [
            max(r[m] for r in group)
            for m in ("normalized", "blockwise_vs_float64", "dense_vs_float64")
        ]
        cosine = min(r["cosine_similarity"] for r in group)
        print(
            f"{dtype} {name:>9} {worst[0]:11.1e} {1 - cosine:12.1e} below 1 "
            f"{worst[1]:12.1e} {worst[2]:8.1e}"
        )


if __name__ == "__main__":
    main()
