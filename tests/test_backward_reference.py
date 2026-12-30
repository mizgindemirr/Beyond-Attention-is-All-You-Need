"""Optional comparison of all manual gradients with PyTorch autograd.

The PyTorch side is written with elementary operations and evaluated by autograd, so no
formula is shared with the package. Shared key/value heads are expanded with
``repeat_interleave``, whose derivative is the accumulation under test. In addition the
gradients of ``torch.nn.MultiheadAttention`` and of the grouped-query mode of
``scaled_dot_product_attention`` (PyTorch 2.5 and later) are compared.

Tolerance: a gradient entry is a sum of products along the sequence, the feature and the
batch axes. Entries can be small through cancellation, so errors are measured relative to
the largest entry of the same array: ``|difference| <= 64 eps max |reference|``. The gradient
of a key bias is exactly zero; there the largest entry of the query gradient is used.

Run ``pytest tests/test_backward_reference.py -rP`` to print the measured differences.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from attention import (  # noqa: E402
    GroupedQueryAttention,
    MultiHeadAttention,
    SelfAttention,
    SlidingWindowAttention,
    causal_mask,
    padding_mask,
    sliding_window_mask,
    softmax,
)
from attention.backward import (  # noqa: E402
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    self_attention_forward,
    single_head_attention_backward,
    sliding_window_layer_backward,
    sliding_window_layer_forward,
    softmax_backward,
)
from experiments.gradient_checking import EXACTLY_ZERO, build_cases  # noqa: E402
from experiments.layer_parameters import get_parameter_gradients, get_parameters  # noqa: E402
from tests.test_reference import torch_grouped_attention, torch_multi_head  # noqa: E402

FACTOR = 64
DTYPES = [np.float32, np.float64]


def assert_close(label, actual, reference, scale=None, factor=FACTOR):
    assert actual.dtype == reference.dtype and actual.shape == reference.shape, label
    eps = np.finfo(actual.dtype).eps
    scale = np.abs(reference).max() if scale is None else scale
    error = np.abs(actual - reference).max()
    print(f"{label} {actual.dtype}: max abs = {error:.2e} ({error / (eps * scale):.2f} eps)")
    assert error <= factor * eps * scale, label


def torch_softmax(scores, mask):
    """Masked softmax with zero rows, as defined by the package, for autograd."""
    if mask is None:
        return torch.softmax(scores, dim=-1)
    mask = torch.from_numpy(np.array(mask)).expand(scores.shape)
    some = mask.any(dim=-1, keepdim=True)
    # Empty rows are computed unmasked and multiplied by zero, which avoids NaN gradients.
    return torch.softmax(scores.masked_fill(~mask & some, -torch.inf), dim=-1) * some


def torch_layer(variables, num_heads, num_kv_heads, mask):
    """Evaluate a layer from its named variables."""

    def project(name, a, heads):
        y = a @ variables[f"{name}.weight"]
        if f"{name}.bias" in variables:
            y = y + variables[f"{name}.bias"]
        return y.unflatten(-1, (heads, -1)).transpose(-2, -3)

    x = variables["x"]
    source = variables.get("source", x)
    q = project("query", x, num_heads)
    k, v = (
        project(n, source, num_kv_heads).repeat_interleave(num_heads // num_kv_heads, dim=-3)
        for n in ("key", "value")
    )
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    mask = None if mask is None else np.expand_dims(mask, -3)  # head axis
    heads = (torch_softmax(scores, mask) @ v).transpose(-2, -3).flatten(-2)
    if "output.weight" not in variables:
        return heads
    return project("output", heads, 1).squeeze(-3)


def torch_case(case, variables):
    if case.name == "softmax":
        return torch_softmax(variables["logits"], case.mask)
    if case.name == "scaled dot-product":
        q, k, v = (variables[n] for n in ("query", "key", "value"))
        return torch_softmax(q @ k.transpose(-1, -2) / 2, case.mask) @ v  # sqrt(d_k) = 2
    return torch_layer(variables, case.num_heads, case.num_kv_heads, case.mask)


CASE_NAMES = [case.name for case in build_cases()]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASE_NAMES)
def test_all_mechanisms(name, dtype):
    case = next(c for c in build_cases(dtype) if c.name == name)
    variables = {
        n: torch.from_numpy(a.copy()).requires_grad_() for n, a in case.variables.items()
    }
    output = torch_case(case, variables)
    upstream = case.upstream()
    output.backward(torch.from_numpy(upstream))
    actual = case.gradients(case.variables, upstream)
    assert_close(f"{name}: output", case.evaluate(case.variables), output.detach().numpy())
    for variable, tensor in variables.items():
        reference = tensor.grad.numpy()
        scale = None
        if variable in EXACTLY_ZERO:
            scale = np.abs(actual["query.bias"]).max()
        assert_close(f"{name}: {variable}", actual[variable], reference, scale)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spread", [1.0, 10.0])
def test_softmax_and_attention_on_larger_problems(dtype, spread):
    rng = np.random.default_rng(0)
    logits = (spread * rng.normal(size=(16, 128))).astype(dtype)
    upstream = rng.normal(size=(16, 128)).astype(dtype)
    z = torch.from_numpy(logits).requires_grad_()
    torch.softmax(z, dim=-1).backward(torch.from_numpy(upstream))
    gradient = softmax_backward(softmax(logits), upstream)
    assert_close(f"softmax(spread={spread})", gradient, z.grad.numpy())

    shapes = ((4, 48, 64), (4, 96, 64), (4, 96, 32), (4, 48, 32))
    q, k, v, upstream = (rng.normal(size=s).astype(dtype) for s in shapes)
    tensors = [torch.from_numpy(a.copy()).requires_grad_() for a in (q, k, v)]
    torch.nn.functional.scaled_dot_product_attention(*tensors).backward(torch.from_numpy(upstream))
    _, context = scaled_dot_product_attention_forward(q, k, v)
    gradients = scaled_dot_product_attention_backward(context, upstream)
    for name, tensor in zip(("query", "key", "value"), tensors):
        assert_close(f"large attention: {name}", getattr(gradients, name), tensor.grad.numpy())


def native_parameter_gradients(module):
    """Return the parameter gradients of ``nn.MultiheadAttention`` under our names."""
    names = ("query", "key", "value")
    if module.in_proj_weight is not None:
        weights = module.in_proj_weight.grad.chunk(3)
    else:
        weights = [getattr(module, f"{n}_proj_weight").grad for n in "qkv"]
    result = {f"{n}.weight": w.T for n, w in zip(names, weights)}
    result |= {f"{n}.bias": b for n, b in zip(names, module.in_proj_bias.grad.chunk(3))}
    result["output.weight"] = module.out_proj.weight.grad.T
    result["output.bias"] = module.out_proj.bias.grad
    return {n: g.numpy() for n, g in result.items()}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["causal", "cross", "sliding"])
def test_native_multi_head_module(dtype, kind):
    rng = np.random.default_rng(1)
    d_source = 20 if kind == "cross" else None
    layer = MultiHeadAttention.initialize(
        32, 4, rng, d_source=d_source, causal=kind != "cross", bias=True, dtype=dtype
    )
    x, upstream = rng.normal(size=(2, 3, 24, 32)).astype(dtype)
    source = rng.normal(size=(3, 30, 20)).astype(dtype)
    tx = torch.from_numpy(x.copy()).requires_grad_()
    ts = torch.from_numpy(source.copy()).requires_grad_() if kind == "cross" else tx
    # No padding here: PyTorch returns NaN gradients for queries without keys.
    mask = {
        "causal": causal_mask(24),
        "cross": np.ones((24, 30), bool),
        "sliding": sliding_window_mask(24, 5, causal=True),
    }[kind]
    module = torch_multi_head(layer)
    output, _ = module(tx, ts, ts, attn_mask=torch.from_numpy(~mask), need_weights=False)
    output.backward(torch.from_numpy(upstream))
    if kind == "sliding":
        window = SlidingWindowAttention(layer, 5)
        _, context = sliding_window_layer_forward(window, x)
        gradients = sliding_window_layer_backward(context, upstream)
    else:
        arguments = (x, source) if kind == "cross" else (x,)
        gradients = multi_head_attention_backward(
            multi_head_attention_forward(layer, *arguments)[1], upstream
        )
    assert_close(f"nn.MultiheadAttention({kind}): input", gradients.input, tx.grad.numpy())
    if kind == "cross":
        assert_close(f"nn.MultiheadAttention({kind}): source", gradients.source, ts.grad.numpy())
    actual = get_parameter_gradients(gradients)
    for name, reference in native_parameter_gradients(module).items():
        scale = np.abs(actual["query.bias"]).max() if name in EXACTLY_ZERO else None
        assert_close(f"nn.MultiheadAttention({kind}): {name}", actual[name], reference, scale)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("num_kv_heads", [1, 2, 4, 8])
def test_native_grouped_query_attention(dtype, num_kv_heads):
    rng = np.random.default_rng(2)
    layer = GroupedQueryAttention.initialize(32, 8, num_kv_heads, rng, dtype=dtype)
    x, upstream = rng.normal(size=(2, 3, 24, 32)).astype(dtype)
    valid = padding_mask([24, 10, 1])
    mask = causal_mask(24) & valid[:, np.newaxis, np.newaxis, :]
    layer = GroupedQueryAttention(
        layer.query, layer.key, layer.value, layer.output, 8, num_kv_heads, causal=True
    )
    tensors = {
        n: torch.from_numpy(a.copy()).requires_grad_() for n, a in get_parameters(layer).items()
    }
    tx = torch.from_numpy(x.copy()).requires_grad_()
    q, k, v = (
        (tx @ tensors[f"{n}.weight"]).unflatten(-1, (heads, -1)).transpose(-2, -3)
        for n, heads in (("query", 8), ("key", num_kv_heads), ("value", num_kv_heads))
    )
    output = torch_grouped_attention(q, k, v, torch.from_numpy(mask))
    output = output.transpose(-2, -3).flatten(-2) @ tensors["output.weight"]
    output.backward(torch.from_numpy(upstream))
    _, context = grouped_query_attention_forward(layer, x, key_padding_mask=valid)
    gradients = grouped_query_attention_backward(context, upstream)
    label = f"enable_gqa(g={num_kv_heads})"
    assert_close(f"{label}: input", gradients.input, tx.grad.numpy())
    actual = get_parameter_gradients(gradients)
    for name, tensor in tensors.items():
        assert_close(f"{label}: {name}", actual[name], tensor.grad.numpy())


def test_float16_matches_rounded_float32_autograd():
    # Contract: accumulation in float32, one rounding of the forward result per stage and
    # one rounding of the gradients. A function without projections has no other stage.
    rng = np.random.default_rng(3)
    q, k, v, upstream = (
        rng.normal(size=s).astype(np.float16) for s in ((8, 16), (12, 16), (12, 4), (8, 4))
    )
    tensors = [torch.from_numpy(a.astype(np.float32)).requires_grad_() for a in (q, k, v)]
    output = torch.nn.functional.scaled_dot_product_attention(*tensors)
    output.backward(torch.from_numpy(upstream.astype(np.float32)))
    _, context = scaled_dot_product_attention_forward(q, k, v)
    gradients = scaled_dot_product_attention_backward(context, upstream)
    for name, tensor in zip(("query", "key", "value"), tensors):
        reference = tensor.grad.numpy()
        assert getattr(gradients, name).dtype == np.float16
        eps = np.finfo(np.float16).eps
        np.testing.assert_allclose(getattr(gradients, name), reference, rtol=eps, atol=1e-6)


def test_single_head_layer_with_longer_sequences():
    rng = np.random.default_rng(4)
    layer = SelfAttention.initialize(16, 8, 12, rng, causal=True, dtype=np.float64)
    x, upstream = rng.normal(size=(200, 16)), rng.normal(size=(200, 12))
    variables = {
        n: torch.from_numpy(a.copy()).requires_grad_() for n, a in get_parameters(layer).items()
    }
    variables["x"] = torch.from_numpy(x.copy()).requires_grad_()
    torch_layer(variables, 1, 1, causal_mask(200)).backward(torch.from_numpy(upstream))
    gradients = single_head_attention_backward(self_attention_forward(layer, x)[1], upstream)
    assert_close("long self-attention: input", gradients.input, variables["x"].grad.numpy())
    for name, array in get_parameter_gradients(gradients).items():
        assert_close(f"long self-attention: {name}", array, variables[name].grad.numpy())
