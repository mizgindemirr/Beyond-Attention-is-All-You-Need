"""Evaluate one attention layer of GPT-2 with NumPy and compare it with PyTorch.

Needs the optional dependencies and downloads GPT-2 (0.5 GB) on first use:

    python -m pip install -e ".[pretrained]"
    python examples/pretrained_attention.py
"""

import numpy as np
import torch

from attention.analysis import attention_on_targets, first_token_targets, normalized_head_entropy
from attention.analysis.pretrained import (
    MODELS,
    adapt_attention,
    load_model,
    record_attention,
    trace_arrays,
)
from attention.masking import causal_mask

LAYER = 5

model, tokenizer = load_model(MODELS["gpt2"])
tokens = torch.tensor([tokenizer.encode("The museum opened in 1911. The museum opened in")])

# The activations of the reference implementation, recorded while the whole model runs.
with torch.no_grad(), record_attention(model, [LAYER]) as traces:
    model(tokens, use_cache=False)
reference = trace_arrays(traces[LAYER])

# The same layer in NumPy: weights copied, fused projection split into Q, K and V.
layer = adapt_attention(model, LAYER)
trace, _ = layer.forward(reference.inputs)
for name in ("query", "weights", "heads", "output"):
    difference = np.abs(getattr(trace, name) - getattr(reference, name)).max()
    print(f"{name:<8} {getattr(trace, name).shape!s:<18} largest difference {difference:.1e}")

# Token by token with a key/value cache.
cached = layer.cached()
cache = cached.new_cache(batch_size=1, capacity=tokens.shape[1])
steps = [
    cached.decode(reference.inputs[:, t : t + 1], cache).output for t in range(tokens.shape[1])
]
difference = np.abs(np.concatenate(steps, axis=1) - reference.output).max()
print(f"cached decoding: largest difference {difference:.1e}")

entropy = normalized_head_entropy(trace.weights, mask=causal_mask(tokens.shape[1]))[0]
first = attention_on_targets(trace.weights, first_token_targets(tokens.shape[1]))[0]
for head in range(layer.num_heads):
    print(f"head {head:>2}: normalised entropy {entropy[head]:.2f}, on token 0 {first[head]:.2f}")
