"""Optional comparison of blockwise attention with PyTorch and its autograd.

Outputs and gradients of all wrapped layers are compared with a PyTorch evaluation from
elementary operations, and the attention function with the native
``scaled_dot_product_attention``. Tolerances are those of ``test_backward_reference.py``.

Run ``pytest tests/test_blockwise_reference.py -rP`` to print the measured differences.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from attention import causal_mask, padding_mask  # noqa: E402
from attention.backward import (  # noqa: E402
    blockwise_attention_backward,
    blockwise_attention_forward,
)
from experiments.blockwise_validation import build_cases  # noqa: E402
from experiments.gradient_checking import EXACTLY_ZERO  # noqa: E402
from tests.test_backward_reference import assert_close, torch_case  # noqa: E402

DTYPES = [np.float32, np.float64]
BLOCKS = [(2, 3), (4, 2), (64, 64)]
CASE_NAMES = [case.name for case in build_cases(blocks=(2, 3))]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("name", CASE_NAMES)
def test_layers(name, blocks, dtype):
    case = next(c for c in build_cases(dtype, blocks) if c.name == name)
    variables = {
        n: torch.from_numpy(a.copy()).requires_grad_() for n, a in case.variables.items()
    }
    output = torch_case(case, variables)
    upstream = case.upstream()
    output.backward(torch.from_numpy(upstream))
    actual = case.gradients(case.variables, upstream)
    label = f"{name} {blocks}"
    assert_close(f"{label}: output", case.evaluate(case.variables), output.detach().numpy())
    for variable, tensor in variables.items():
        scale = np.abs(actual["query.bias"]).max() if variable in EXACTLY_ZERO else None
        assert_close(f"{label}: {variable}", actual[variable], tensor.grad.numpy(), scale)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("spread", [0.1, 1.0, 10.0])
def test_native_attention_on_longer_sequences(dtype, masked, spread):
    rng = np.random.default_rng(0)
    shapes = ((3, 2, 300, 16), (3, 2, 300, 16), (3, 2, 300, 8), (3, 2, 300, 8))
    q, k, v, upstream = (rng.normal(size=s).astype(dtype) for s in shapes)
    q *= dtype(spread)
    valid = padding_mask([300, 140, 1])[:, np.newaxis, :]
    tensors = [torch.from_numpy(a.copy()).requires_grad_() for a in (q, k, v)]
    mask = torch.from_numpy(valid[..., np.newaxis, :] & causal_mask(300)) if masked else None
    reference = torch.nn.functional.scaled_dot_product_attention(*tensors, attn_mask=mask)
    reference.backward(torch.from_numpy(upstream))
    result, context = blockwise_attention_forward(
        q, k, v, causal=masked, key_padding_mask=valid if masked else None,
        query_block_size=37, key_block_size=64,
    )
    gradients = blockwise_attention_backward(context, upstream)
    label = f"native attention (masked={masked}, spread={spread})"
    # Large scores amplify the rounding error of the scores in both implementations.
    factor = 64 * max(1.0, spread)
    assert_close(f"{label}: output", result.output, reference.detach().numpy(), factor=factor)
    for name, tensor in zip(("query", "key", "value"), tensors):
        actual = getattr(gradients, name)
        assert_close(f"{label}: {name}", actual, tensor.grad.numpy(), factor=factor)
