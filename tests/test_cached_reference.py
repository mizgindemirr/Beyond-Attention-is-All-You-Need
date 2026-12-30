"""Optional comparison of cached decoding with PyTorch; skipped when PyTorch is not installed.

Two references are used with the weights of the NumPy layers:

* an independent incremental decoder in PyTorch, which concatenates past keys and values, repeats
  shared key/value heads and passes an explicit mask built from *absolute positions* to
  ``torch.nn.functional.scaled_dot_product_attention``;
* ``torch.nn.MultiheadAttention`` on the whole sequence with a causal mask.

Tolerances are those of ``tests/test_reference.py``: ``64 eps`` relative to each element plus
``8 eps``, since all scores are of order one. Run ``pytest tests/test_cached_reference.py -rP`` to
print the measured differences.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from attention import (  # noqa: E402
    BlockwiseAttention,
    CachedAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    SlidingWindowAttention,
)
from tests.test_reference import assert_close  # noqa: E402

WIDTH, HEADS, LENGTH, START = 32, 4, 48, 100
CHUNKS = {"token by token": [1] * LENGTH, "chunks": [20, 1, 1, 9, 17], "prefill": [LENGTH]}


def torch_decoder(layer, window):
    """Return a function that decodes chunks with an explicit list of past keys and values."""
    if isinstance(layer, MultiHeadAttention):
        maps, groups = (*vars(layer.projection).values(), layer.output_projection), layer.num_heads
    else:
        maps, groups = (layer.query, layer.key, layer.value, layer.output), layer.num_kv_heads
    maps = [[torch.from_numpy(a) for a in (p.weight.T.copy(), p.bias)] for p in maps]
    past = {"k": [], "v": [], "valid": [], "position": []}

    def project(x, weights, heads):
        y = torch.nn.functional.linear(x, *weights)
        return y.unflatten(-1, (heads, -1)).transpose(1, 2)

    def decode(x, valid, start):
        q = project(x, maps[0], HEADS)
        position = torch.arange(start, start + x.shape[1])
        for name, part in (
            ("k", project(x, maps[1], groups).repeat_interleave(HEADS // groups, dim=1)),
            ("v", project(x, maps[2], groups).repeat_interleave(HEADS // groups, dim=1)),
            ("valid", valid),
            ("position", position),
        ):
            past[name].append(part)
        keys, values = torch.cat(past["k"], dim=2), torch.cat(past["v"], dim=2)
        distance = position[:, None] - torch.cat(past["position"])[None, :]
        mask = distance >= 0
        if window is not None:
            mask &= distance < window
        mask = mask & torch.cat(past["valid"], dim=1)[:, None, None, :]
        heads = torch.nn.functional.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        return torch.nn.functional.linear(heads.transpose(1, 2).flatten(2), *maps[3])

    return decode


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS)
# Sliding-window attention is defined for multi-head layers only.
@pytest.mark.parametrize(
    ("evaluation", "groups"),
    [(e, g) for e in ("dense", "blockwise") for g in (1, 2, 4)] + [("window", HEADS)],
)
def test_incremental_decoding(evaluation, groups, chunks, dtype):
    rng = np.random.default_rng(0)
    options = {"causal": True, "bias": True, "dtype": dtype}
    if evaluation == "window":
        layer = MultiHeadAttention.initialize(WIDTH, HEADS, rng, **options)
    else:
        layer = GroupedQueryAttention.initialize(WIDTH, HEADS, groups, rng, **options)
    window = 7 if evaluation == "window" else None
    wrap = {
        "dense": lambda a: a,
        "blockwise": lambda a: BlockwiseAttention(a, 8, 8),
        "window": lambda a: SlidingWindowAttention(a, window),
    }[evaluation]
    x = rng.normal(size=(2, LENGTH, WIDTH)).astype(dtype)
    valid = rng.random((2, LENGTH)) < 0.8
    valid[:, 0] = True
    if window is not None:
        valid[:, ::window] = True  # PyTorch returns NaN for queries without any key
    reference = torch_decoder(layer, window)
    cached = CachedAttention(wrap(layer))
    capacity = {} if window else {"capacity": LENGTH}
    cache = cached.new_cache(2, start_position=START, **capacity)
    actual, expected = [], []
    for size in chunks:
        start = cache.position - START
        part = slice(start, start + size)
        actual.append(cached.decode(x[:, part], cache, key_padding_mask=valid[:, part]).output)
        expected.append(
            reference(torch.from_numpy(x[:, part]), torch.from_numpy(valid[:, part]), START + start)
        )
    assert_close(
        f"{evaluation}, g={groups}, {len(chunks)} chunks",
        np.concatenate(actual, axis=1),
        torch.cat(expected, dim=1),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_token_by_token_equals_torch_multihead_attention(dtype):
    rng = np.random.default_rng(1)
    layer = MultiHeadAttention.initialize(WIDTH, HEADS, rng, causal=True, bias=True, dtype=dtype)
    module = torch.nn.MultiheadAttention(
        WIDTH, HEADS, batch_first=True, dtype=getattr(torch, np.dtype(dtype).name)
    )
    p = layer.projection
    joint = [np.concatenate([getattr(m, n).T for m in (p.query, p.key, p.value)])
             for n in ("weight", "bias")]
    with torch.no_grad():
        for target, source in (
            (module.in_proj_weight, joint[0]),
            (module.in_proj_bias, joint[1]),
            (module.out_proj.weight, layer.output_projection.weight.T),
            (module.out_proj.bias, layer.output_projection.bias),
        ):
            target.copy_(torch.from_numpy(source.copy()))
        x = rng.normal(size=(2, LENGTH, WIDTH)).astype(dtype)
        blocked = torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1)
        reference, weights = module(
            *[torch.from_numpy(x)] * 3, attn_mask=blocked, average_attn_weights=False
        )
    cached = CachedAttention(layer)
    cache = cached.new_cache(2, capacity=LENGTH)
    steps = [cached.decode(x[:, [t]], cache, return_weights=True) for t in range(LENGTH)]
    assert_close("output", np.concatenate([s.output for s in steps], axis=1), reference)
    for t in (0, 17, LENGTH - 1):
        assert_close(f"weights[{t}]", steps[t].weights[:, :, 0], weights[:, :, t, : t + 1])
