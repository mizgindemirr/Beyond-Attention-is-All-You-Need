"""Accuracy of the manual gradients of every mechanism.

Finite differences
------------------
For every mechanism the gradient of ``L = sum(R * Y)`` with a fixed standard normal ``R``
is compared, in float64, with central differences for a range of steps. The error of a
central difference is the sum of a truncation error proportional to ``h^2`` and a
rounding error proportional to ``eps / h``. The step sweep shows both regimes: an error in the
analytic gradient would appear as a floor that does not depend on ``h``.

Precision
---------
The same problems, whose inputs and parameters are representable in float16, are
differentiated in float16 and float32 and compared with the float64 result.

Vanishing gradients
-------------------
A bias of the key projection adds the same number to all scores of a query. Softmax does not
change, so the exact gradient of ``key.bias`` is zero for every input. The computed one
consists of rounding errors only, and relative measures are meaningless. These rows are
marked ``exactly_zero``; only their absolute errors should be used.

Run ``python -m experiments.gradient_checking`` from the repository root.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from attention import (
    CrossAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
    SelfAttention,
    SlidingWindowAttention,
    causal_mask,
    padding_mask,
    scaled_dot_product_attention,
    sliding_window_mask,
    softmax,
)
from attention.backward import (
    compare_gradients,
    cross_attention_forward,
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
    multi_query_attention_backward,
    multi_query_attention_forward,
    numerical_gradient,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    self_attention_forward,
    single_head_attention_backward,
    sliding_window_layer_backward,
    sliding_window_layer_forward,
    softmax_backward,
)
from experiments.layer_parameters import (
    Layer,
    get_parameter_gradients,
    get_parameters,
    with_parameters,
)
from experiments.scaling_analysis import write_csv

SEED = 0
STEPS = tuple(10.0**-k for k in range(1, 12))
EXACTLY_ZERO = ("key.bias",)
RESULTS = Path(__file__).parent / "results"
Arrays = dict[str, np.ndarray]


@dataclass(frozen=True)
class Case:
    """A differentiable function of named arrays together with its manual gradient.

    ``mask`` is the combined dense mask of a layer, ``(T, S)`` or ``(B, T, S)``. It is not
    used by the package but lets an independent implementation evaluate the same function.
    """

    name: str
    variables: Arrays
    evaluate: Callable[[Arrays], np.ndarray]
    gradients: Callable[[Arrays, np.ndarray], Arrays]
    num_heads: int | None = None
    num_kv_heads: int | None = None
    mask: np.ndarray | None = None

    def upstream(self) -> np.ndarray:
        """Return the fixed upstream gradient ``R``."""
        output = self.evaluate(self.variables)
        rng = np.random.default_rng([SEED, 1])
        return half(rng.standard_normal(output.shape)).astype(output.dtype)


def half(x: np.ndarray) -> np.ndarray:
    """Round to float16, so that every supported dtype represents the same problem."""
    return x.astype(np.float16)


def layer_case(
    name: str,
    layer: Layer,
    forward: Callable,
    backward: Callable,
    sequences: Arrays,
    mask: np.ndarray | None,
    num_heads: int,
    num_kv_heads: int,
    **masks: np.ndarray,
) -> Case:
    """Build the case of a layer; its variables are the sequences and all parameters."""
    names = tuple(sequences)

    def rebuild(variables: Arrays) -> Layer:
        return with_parameters(layer, {k: variables[k] for k in get_parameters(layer)})

    def evaluate(variables: Arrays) -> np.ndarray:
        return rebuild(variables)(*(variables[n] for n in names), **masks).output

    def gradients(variables: Arrays, upstream: np.ndarray) -> Arrays:
        inputs = (variables[n] for n in names)
        _, context = forward(rebuild(variables), *inputs, **masks)
        result = backward(context, upstream)
        by_sequence = {"x": result.input, "source": result.source}
        return {n: by_sequence[n] for n in names} | get_parameter_gradients(result)

    return Case(
        name,
        {**sequences, **get_parameters(layer)},
        evaluate,
        gradients,
        num_heads,
        num_kv_heads,
        mask,
    )


def build_cases(dtype: type = np.float64) -> list[Case]:
    """Return one small problem per mechanism with inputs of the given dtype."""
    rng = np.random.default_rng(SEED)
    batch, length, source_length, d_model, d_source, heads = 2, 6, 7, 8, 5, 4
    x = half(rng.standard_normal((batch, length, d_model))).astype(dtype)
    source = half(rng.standard_normal((batch, source_length, d_source))).astype(dtype)
    valid = padding_mask([6, 4])
    source_valid = padding_mask([7, 3])
    causal = causal_mask(length) & valid[:, np.newaxis, :]
    # Cross-attention with random exclusions, one of which removes all keys of a query.
    allowed = rng.random((length, source_length)) < 0.7
    allowed[2] = False
    cross = allowed & source_valid[:, np.newaxis, :]

    def prepare(layer: Layer) -> Layer:
        """Round the weights to float16 and replace zero biases by random ones."""
        parameters = {}
        for name, array in get_parameters(layer).items():
            values = rng.standard_normal(array.shape) if name.endswith("bias") else array
            parameters[name] = half(values).astype(dtype)
        return with_parameters(layer, parameters)

    options = {"bias": True, "dtype": np.float64}
    logits = half(3 * rng.standard_normal((4, 9))).astype(dtype)
    logits_mask = rng.random((4, 9)) < 0.7
    logits_mask[1] = False
    q, k, v = (
        half(rng.standard_normal(shape)).astype(dtype)
        for shape in ((3, 1, length, 4), (batch, source_length, 4), (1, source_length, 5))
    )

    def attention_gradients(variables: Arrays, upstream: np.ndarray) -> Arrays:
        _, context = scaled_dot_product_attention_forward(
            *(variables[n] for n in ("query", "key", "value")), cross
        )
        result = scaled_dot_product_attention_backward(context, upstream)
        return {n: getattr(result, n) for n in ("query", "key", "value")}

    cases = [
        Case(
            "softmax",
            {"logits": logits},
            lambda a: softmax(a["logits"], mask=logits_mask),
            lambda a, g: {
                "logits": softmax_backward(softmax(a["logits"], mask=logits_mask), g)
            },
            mask=logits_mask,
        ),
        Case(
            "scaled dot-product",
            {"query": q, "key": k, "value": v},
            lambda a: scaled_dot_product_attention(
                a["query"], a["key"], a["value"], cross
            ).output,
            attention_gradients,
            mask=cross,
        ),
        layer_case(
            "self (causal, padded)",
            prepare(SelfAttention.initialize(d_model, 4, 3, rng, causal=True, **options)),
            self_attention_forward,
            single_head_attention_backward,
            {"x": x},
            causal,
            1,
            1,
            key_padding_mask=valid,
        ),
        layer_case(
            "cross",
            prepare(CrossAttention.initialize(d_model, d_source, 4, 3, rng, **options)),
            cross_attention_forward,
            single_head_attention_backward,
            {"x": x, "source": source},
            cross,
            1,
            1,
            key_padding_mask=source_valid,
            attention_mask=allowed,
        ),
    ]
    mechanisms = (
        (
            "multi-head",
            MultiHeadAttention,
            (),
            heads,
            multi_head_attention_forward,
            multi_head_attention_backward,
        ),
        (
            "grouped-query",
            GroupedQueryAttention,
            (2,),
            2,
            grouped_query_attention_forward,
            grouped_query_attention_backward,
        ),
        (
            "multi-query",
            MultiQueryAttention,
            (),
            1,
            multi_query_attention_forward,
            multi_query_attention_backward,
        ),
    )
    for name, cls, extra, kv_heads, forward, backward in mechanisms:
        cases.append(
            layer_case(
                f"{name} (causal, padded)",
                prepare(
                    cls.initialize(d_model, heads, *extra, rng, causal=True, **options)
                ),
                forward,
                backward,
                {"x": x},
                causal,
                heads,
                kv_heads,
                key_padding_mask=valid,
            )
        )
        cases.append(
            layer_case(
                f"{name} (cross)",
                prepare(
                    cls.initialize(
                        d_model, heads, *extra, rng, d_source=d_source, **options
                    )
                ),
                forward,
                backward,
                {"x": x, "source": source},
                cross,
                heads,
                kv_heads,
                key_padding_mask=source_valid,
                attention_mask=allowed,
            )
        )
    window_valid = padding_mask([6, 2])  # the last windows contain only padding
    for is_causal, window in ((True, 3), (False, 2)):
        inner = prepare(
            MultiHeadAttention.initialize(
                d_model, heads, rng, causal=is_causal, **options
            )
        )
        banded = sliding_window_mask(length, window, causal=is_causal)
        for local in (True, False):
            cases.append(
                layer_case(
                    f"sliding window ({'local' if local else 'dense'}, "
                    f"{'causal' if is_causal else 'bidirectional'})",
                    SlidingWindowAttention(inner, window, local=local),
                    sliding_window_layer_forward,
                    sliding_window_layer_backward,
                    {"x": x},
                    banded & window_valid[:, np.newaxis, :],
                    heads,
                    heads,
                    key_padding_mask=window_valid,
                )
            )
    return cases


def finite_difference_rows(steps: tuple[float, ...] = STEPS) -> list[dict]:
    """Compare manual and numerical float64 gradients for every variable and step."""
    rows = []
    for case in build_cases():
        upstream = case.upstream()
        manual = case.gradients(case.variables, upstream)
        for name, value in case.variables.items():

            def loss(array: np.ndarray, case: Case = case, name: str = name) -> float:
                output = case.evaluate({**case.variables, name: array})
                return float(np.sum(upstream * output))

            for step in steps:
                error = compare_gradients(
                    manual[name], numerical_gradient(loss, value, step)
                )
                rows.append(
                    {
                        "mechanism": case.name,
                        "variable": name,
                        "exactly_zero": name in EXACTLY_ZERO,
                        "step": step,
                    }
                    | error._asdict()
                )
    return rows


def precision_rows() -> list[dict]:
    """Compare float16 and float32 gradients with float64 gradients."""
    rows = []
    references = build_cases(np.float64)
    for dtype in (np.float16, np.float32):
        for case, reference in zip(build_cases(dtype), references):
            actual = case.gradients(case.variables, case.upstream())
            exact = reference.gradients(reference.variables, reference.upstream())
            for name in case.variables:
                assert actual[name].dtype == dtype
                largest = float(np.abs(exact[name]).max())
                error = compare_gradients(actual[name], exact[name])
                rows.append(
                    {
                        "mechanism": case.name,
                        "variable": name,
                        "exactly_zero": name in EXACTLY_ZERO,
                        "dtype": np.dtype(dtype).name,
                        "largest_gradient": largest,
                    }
                    | error._asdict()
                )
    return rows


def main() -> None:
    """Run both comparisons and store the results."""
    sweep = finite_difference_rows()
    write_csv(RESULTS / "gradient_checking.csv", sweep)
    write_csv(RESULTS / "gradient_precision.csv", precision_rows())
    print(f"{'step':>8} {'max absolute':>13} {'max relative':>13} {'normalized':>13}")
    for step in STEPS:
        rows = [r for r in sweep if r["step"] == step and not r["exactly_zero"]]
        largest = (
            max(r[m] for r in rows) for m in ("max_absolute", "max_relative", "normalized")
        )
        print(f"{step:8.0e} " + " ".join(f"{value:13.2e}" for value in largest))


if __name__ == "__main__":
    main()
