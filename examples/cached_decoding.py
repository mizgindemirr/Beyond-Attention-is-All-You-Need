"""Prefill and incremental decoding with key/value caches.

The "model" is a single attention layer and the tokens are fixed vectors; nothing is generated.
Run ``python examples/cached_decoding.py`` after installing the package.
"""

import numpy as np

from attention import (
    CachedAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    SlidingWindowAttention,
    padding_mask,
)


def main() -> None:
    """Decode with a full cache, a padded batch and a ring buffer."""
    rng = np.random.default_rng(0)
    batch, prompt, length, d_model = 2, 6, 10, 32
    x = rng.normal(size=(batch, length, d_model)).astype(np.float32)

    # Grouped-query attention: eight query heads, two key/value heads
    layer = GroupedQueryAttention.initialize(d_model, 8, 2, rng, causal=True)
    cached = CachedAttention(layer)
    cache = cached.new_cache(batch, capacity=16)
    outputs = [cached.prefill(x[:, :prompt], cache).output]
    for t in range(prompt, length):
        outputs.append(cached.decode(x[:, t : t + 1], cache).output)
    difference = np.abs(np.concatenate(outputs, axis=1) - layer(x).output).max()
    print("Grouped-query attention")
    print(f"largest difference from one evaluation of the whole sequence: {difference:.1e}")
    print(f"tokens {cache.length} of {cache.capacity}, next position {cache.position}")
    print(f"stored {cache.nbytes} bytes, allocated {cache.allocated_nbytes} bytes")

    # Discard the last tokens, or everything; the buffers are kept
    cache.truncate(prompt)
    repeated = cached.decode(x[:, prompt : prompt + 1], cache).output
    print("decoding again after truncation agrees:", np.allclose(repeated, outputs[1]))
    cache.reset()

    # Prompts of different lengths, padded on the left so that all end at the same slot
    valid = padding_mask([6, 4])[:, ::-1]
    cached.prefill(x[:, :prompt], cache, key_padding_mask=valid)
    result = cached.decode(x[:, prompt : prompt + 1], cache, return_weights=True)
    print("\nLeft padding: valid tokens", cache.valid_lengths)
    print("weights of head 0, second sequence", result.weights[1, 0, 0].round(3))

    # Sliding window: constant memory for sequences of any length
    windowed = CachedAttention(
        SlidingWindowAttention(
            MultiHeadAttention.initialize(d_model, 4, rng, causal=True), window_size=4
        )
    )
    ring = windowed.new_cache(batch)
    for t in range(length):
        windowed.decode(x[:, t : t + 1], ring)
    print("\nRing buffer: positions in chronological order", ring.positions)
    print("positions by slot", ring.slot_positions, "evicted", ring.evicted)
    print(f"allocated {ring.allocated_nbytes} bytes")


if __name__ == "__main__":
    main()
