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

from attention import (  # noqa: E402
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


def torch_multi_head(layer):
    """Build ``torch.nn.MultiheadAttention`` with the parameters of ``layer``."""
    p, out = layer.projection, layer.output_projection
    module = torch.nn.MultiheadAttention(
        p.query.d_in,
        layer.num_heads,
        kdim=p.key.d_in,
        vdim=p.value.d_in,
        batch_first=True,
        dtype=torch.from_numpy(out.weight).dtype,
    )
    # PyTorch maps column vectors, hence the transposes.
    q, k, v = (torch.from_numpy(m.weight.T.copy()) for m in (p.query, p.key, p.value))
    state = {
        "in_proj_bias": torch.from_numpy(
            np.concatenate([m.bias for m in (p.query, p.key, p.value)])
        ),
        "out_proj.weight": torch.from_numpy(out.weight.T.copy()),
        "out_proj.bias": torch.from_numpy(out.bias),
    }
    if p.key.d_in == p.query.d_in:
        state["in_proj_weight"] = torch.cat([q, k, v])
    else:
        state |= {"q_proj_weight": q, "k_proj_weight": k, "v_proj_weight": v}
    module.load_state_dict(state, strict=True)
    return module


def with_random_biases(layer, rng):
    """Return ``layer`` with its zero biases replaced by random ones."""
    p = layer.projection
    parts = [
        type(m)(m.weight, rng.normal(size=m.d_out).astype(m.weight.dtype))
        for m in (p.query, p.key, p.value, layer.output_projection)
    ]
    return type(layer)(type(p)(*parts[:3]), parts[3], layer.num_heads, layer.causal)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_heads", [1, 4, 8])
def test_multi_head_causal_self_attention_with_padding(dtype, num_heads):
    rng = np.random.default_rng(8)
    layer = with_random_biases(
        MultiHeadAttention.initialize(
            32, num_heads, rng, causal=True, bias=True, dtype=dtype
        ),
        rng,
    )
    (x,) = random_arrays(9, dtype, (3, 10, 32))
    valid = padding_mask([10, 6, 1])
    tx = torch.from_numpy(x)
    with torch.no_grad():  # PyTorch masks mark excluded positions, hence the inversion
        output, weights = torch_multi_head(layer)(
            tx,
            tx,
            tx,
            key_padding_mask=torch.from_numpy(~valid),
            attn_mask=torch.from_numpy(~causal_mask(10)),
            average_attn_weights=False,
        )
    result = layer(x, key_padding_mask=valid)
    assert_close(f"multi-head self-attention(h={num_heads})", result.output, output)
    assert_close(f"multi-head self-attention weights(h={num_heads})", result.weights, weights)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multi_head_cross_attention(dtype):
    rng = np.random.default_rng(10)
    layer = with_random_biases(
        MultiHeadAttention.initialize(32, 4, rng, d_source=20, bias=True, dtype=dtype), rng
    )
    x, source = random_arrays(11, dtype, (3, 10, 32), (3, 13, 20))
    ts = torch.from_numpy(source)
    with torch.no_grad():
        output, weights = torch_multi_head(layer)(
            torch.from_numpy(x), ts, ts, average_attn_weights=False
        )
    result = layer(x, source)
    assert_close("multi-head cross-attention", result.output, output)
    assert_close("multi-head cross-attention weights", result.weights, weights)


def torch_grouped_attention(q, k, v, mask):
    """Grouped-query attention of ``(..., h, T, d)`` and ``(..., g, S, d)`` tensors.

    ``enable_gqa`` was added in PyTorch 2.5. Older versions raise ``TypeError`` for the
    unknown argument; there the KV heads are expanded explicitly, which is the definition of
    grouped-query attention.
    """
    attention = torch.nn.functional.scaled_dot_product_attention
    try:
        return attention(q, k, v, attn_mask=mask, enable_gqa=True)
    except TypeError:
        repeats = q.shape[-3] // k.shape[-3]
        k, v = (a.repeat_interleave(repeats, dim=-3) for a in (k, v))
        return attention(q, k, v, attn_mask=mask)


def torch_shared_kv(layer, num_kv_heads, x, source, mask):
    """Evaluate a shared-KV layer with PyTorch."""

    def heads(projection, a, count):
        y = torch.nn.functional.linear(
            torch.from_numpy(a),
            torch.from_numpy(projection.weight).T,
            torch.from_numpy(projection.bias),
        )
        return y.unflatten(-1, (count, -1)).transpose(-2, -3)

    output = torch_grouped_attention(
        heads(layer.query, x, layer.num_heads),
        heads(layer.key, source, num_kv_heads),
        heads(layer.value, source, num_kv_heads),
        torch.from_numpy(mask),
    )
    return torch.nn.functional.linear(
        output.transpose(-2, -3).flatten(-2),
        torch.from_numpy(layer.output.weight).T,
        torch.from_numpy(layer.output.bias),
    )


def test_grouped_attention_without_enable_gqa(monkeypatch):
    # Emulates PyTorch < 2.5, whose function does not know the argument.
    shapes = ((2, 8, 5, 4), (2, 2, 6, 4), (2, 2, 6, 3))
    q, k, v = map(torch.from_numpy, random_arrays(16, np.float64, *shapes))
    mask = torch.ones(5, 6, dtype=torch.bool)
    expected = torch_grouped_attention(q, k, v, mask)
    original = torch.nn.functional.scaled_dot_product_attention

    def without_gqa(query, key, value, attn_mask=None):
        return original(query, key, value, attn_mask=attn_mask)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", without_gqa)
    actual = torch_grouped_attention(q, k, v, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_kv_heads", [1, 2, 4, 8])
@pytest.mark.parametrize("cross", [False, True])
def test_shared_kv_layers(dtype, num_kv_heads, cross):
    rng = np.random.default_rng(12)
    layer = GroupedQueryAttention.initialize(
        32, 8, num_kv_heads, rng, causal=not cross, bias=True, dtype=dtype
    )
    x, source = random_arrays(13, dtype, (3, 10, 32), (3, 13, 32))
    valid = padding_mask([10, 6, 1], max_length=13 if cross else 10)
    mask = valid[:, np.newaxis, np.newaxis, :]
    if not cross:
        source, mask = x, mask & causal_mask(10)
    reference = torch_shared_kv(layer, num_kv_heads, x, source, mask)
    arguments = (x, source) if cross else (x,)
    label = f"grouped-query attention(g={num_kv_heads}, cross={cross})"
    assert_close(label, layer(*arguments, key_padding_mask=valid).output, reference)
    if num_kv_heads == 1:
        multi_query = MultiQueryAttention(
            layer.query, layer.key, layer.value, layer.output, 8, layer.causal
        )
        actual = multi_query(*arguments, key_padding_mask=valid).output
        assert_close(f"multi-query attention(cross={cross})", actual, reference)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("causal", [True, False])
def test_sliding_window(dtype, causal):
    rng = np.random.default_rng(14)
    attention = MultiHeadAttention.initialize(32, 4, rng, causal=causal, bias=True, dtype=dtype)
    (x,) = random_arrays(15, dtype, (3, 40, 32))
    valid = padding_mask([40, 21, 5])
    allowed = sliding_window_mask(40, 8, causal=causal) & valid[:, np.newaxis, :]
    some = allowed.any(axis=-1)  # PyTorch does not define empty rows as zero
    tx = torch.from_numpy(x)
    with torch.no_grad():
        reference, _ = torch_multi_head(attention)(
            tx, tx, tx, attn_mask=torch.from_numpy(np.repeat(~allowed, 4, axis=0))
        )
    actual = SlidingWindowAttention(attention, 8)(x, key_padding_mask=valid).output
    label = f"local sliding window(causal={causal})"
    assert_close(label, actual[some], reference[torch.from_numpy(some)])
