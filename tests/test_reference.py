"""Optional comparison with PyTorch; skipped when PyTorch is not installed.

Tolerances follow from the dtype. Softmax and the layers, whose scores are of order
one, use ``RTOL_FACTOR * eps`` relative to each element plus ``ATOL_FACTOR * eps`` for
elements that are small through cancellation.

Attention with arbitrary scale uses a bound that accounts for conditioning. With
``kappa = s * max_j sum_i |q_i k_ji|``, a computed score has an absolute error of about
``eps * kappa``. It enters a softmax weight as a relative error through both numerator
and denominator, hence twice, and propagates to the output through ``W |V|``:

    |difference| <= 2 * eps * (1 + kappa) * (W |V|).

Fixed tolerances are not meaningful there, because unscaled scores are ``sqrt(d_k)``
times larger and so is their rounding error.

Run ``pytest tests/test_reference.py -rP`` to print the measured differences.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from attention import CrossAttention, SelfAttention, causal_mask, padding_mask  # noqa: E402
from attention import scaled_dot_product_attention, softmax  # noqa: E402

RTOL_FACTOR = 64
ATOL_FACTOR = 8


def attention_tolerance(q, k, v, weights, scale):
    """Elementwise first-order bound on the output difference; see module docstring."""
    factor = 1 / np.sqrt(q.shape[-1]) if scale is None else scale
    kappa = factor * np.max(np.abs(q) @ np.abs(k).swapaxes(-1, -2), axis=-1, keepdims=True)
    return 2 * np.finfo(q.dtype).eps * (1 + kappa) * (weights @ np.abs(v))


def assert_close(label, actual, reference, bound=None):
    reference = reference.numpy()
    assert actual.dtype == reference.dtype and actual.shape == reference.shape
    eps = np.finfo(actual.dtype).eps
    error = np.abs(actual - reference)
    print(f"{label} {actual.dtype}: max abs = {error.max():.2e} ({error.max() / eps:.2f} eps)")
    if bound is None:
        bound = RTOL_FACTOR * eps * np.abs(reference) + ATOL_FACTOR * eps
    ratio = (error / bound).max()
    assert ratio <= 1, f"{label}: difference is {ratio:.2f} times the tolerance"


def random_arrays(seed, dtype, *shapes):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=shape).astype(dtype) for shape in shapes]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("spread", [1.0, 30.0])
def test_softmax(dtype, spread):
    (logits,) = random_arrays(0, dtype, (8, 64))
    logits *= dtype(spread)
    assert_close(
        f"softmax(spread={spread})",
        softmax(logits),
        torch.softmax(torch.from_numpy(logits), dim=-1),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_scaled_dot_product_attention(dtype, masked, scale):
    q, k, v = random_arrays(1, dtype, (4, 16, 64), (4, 24, 64), (4, 24, 32))
    mask = None
    if masked:
        mask = np.random.default_rng(2).random((4, 16, 24)) < 0.5
        mask[..., 0] = True  # PyTorch does not define fully masked rows as zero
    reference = torch.nn.functional.scaled_dot_product_attention(
        *map(torch.from_numpy, (q, k, v)),
        attn_mask=None if mask is None else torch.from_numpy(mask),
        scale=scale,
    )
    result = scaled_dot_product_attention(q, k, v, mask, scale=scale)
    assert_close(
        f"attention(masked={masked}, scale={scale})",
        result.output,
        reference,
        attention_tolerance(q, k, v, result.weights, scale),
    )


def test_float16_matches_rounded_float32_reference():
    # The documented contract is float32 accumulation followed by one rounding. Two
    # float32 results can straddle a rounding boundary, hence one float16 eps.
    q, k, v = random_arrays(3, np.float16, (4, 16, 64), (4, 24, 64), (4, 24, 32))
    reference = torch.nn.functional.scaled_dot_product_attention(
        *(torch.from_numpy(a).float() for a in (q, k, v))
    ).half()
    actual = scaled_dot_product_attention(q, k, v).output
    difference = np.abs(actual.astype(np.float32) - reference.float().numpy())
    print(f"attention float16: max abs = {difference.max():.2e}, "
          f"mismatches = {(difference > 0).mean():.2%}")
    eps = np.finfo(np.float16).eps
    np.testing.assert_allclose(actual, reference.numpy(), rtol=eps, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_causal_self_attention_with_padding(dtype):
    rng = np.random.default_rng(4)
    layer = SelfAttention.initialize(32, 16, 24, rng, causal=True, bias=True, dtype=dtype)
    (x,) = random_arrays(5, dtype, (3, 10, 32))
    valid = padding_mask([10, 6, 1])
    q, k, v = (
        torch.nn.functional.linear(
            torch.from_numpy(x), torch.from_numpy(p.weight).T, torch.from_numpy(p.bias)
        )
        for p in (layer.projection.query, layer.projection.key, layer.projection.value)
    )
    mask = torch.from_numpy(causal_mask(10) & valid[:, np.newaxis, :])
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert_close("self-attention", layer(x, key_padding_mask=valid).output, reference)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cross_attention(dtype):
    rng = np.random.default_rng(6)
    layer = CrossAttention.initialize(32, 20, 16, 24, rng, dtype=dtype)
    x, source = random_arrays(7, dtype, (3, 10, 32), (3, 13, 20))
    w = layer.projection
    tx, ts = torch.from_numpy(x), torch.from_numpy(source)
    reference = torch.nn.functional.scaled_dot_product_attention(
        tx @ torch.from_numpy(w.query.weight),
        ts @ torch.from_numpy(w.key.weight),
        ts @ torch.from_numpy(w.value.weight),
    )
    assert_close("cross-attention", layer(x, source).output, reference)
