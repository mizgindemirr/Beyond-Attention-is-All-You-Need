"""Independent, deliberately simple reference implementations used by the tests.

They follow the definitions with explicit loops over heads, queries and keys, replicate
shared key/value heads physically and call no code from the package.
"""

import math

import numpy as np


def reference_attention(query, key, value, mask, scale=None):
    """Attention of ``(T, d_k)``, ``(S, d_k)``, ``(S, d_v)`` with a ``(T, S)`` mask."""
    scale = 1 / math.sqrt(query.shape[1]) if scale is None else scale
    weights = np.zeros((len(query), len(key)))
    for t, q in enumerate(query):
        allowed = [s for s in range(len(key)) if mask[t, s]]
        scores = [scale * math.fsum(a * b for a, b in zip(q, key[s])) for s in allowed]
        exponentials = [math.exp(z - max(scores)) for z in scores]
        for s, e in zip(allowed, exponentials):
            weights[t, s] = e / math.fsum(exponentials)
    return weights @ value, weights


def reference_layer(layer, num_kv_heads, x, source, mask):
    """Evaluate a shared-KV layer head by head for unbatched inputs."""
    h = layer.num_heads
    per_group = h // num_kv_heads

    def project(p, a, heads):
        y = a @ p.weight + (0 if p.bias is None else p.bias)
        width = y.shape[1] // heads
        return [y[:, i * width : (i + 1) * width] for i in range(heads)]

    queries = project(layer.query, x, h)
    keys = project(layer.key, source, num_kv_heads)
    values = project(layer.value, source, num_kv_heads)
    # Physical replication: [k0, k0, ..., k1, k1, ...].
    keys = [k for k in keys for _ in range(per_group)]
    values = [v for v in values for _ in range(per_group)]
    results = [
        reference_attention(q, k, v, mask) for q, k, v in zip(queries, keys, values)
    ]
    output = np.concatenate([r[0] for r in results], axis=1) @ layer.output.weight
    if layer.output.bias is not None:
        output = output + layer.output.bias
    return output, np.stack([r[1] for r in results])


def reference_attention_gradients(query, key, value, mask, upstream, scale=None):
    """Gradients of ``sum(upstream * output)`` with one explicit Jacobian per query."""
    scale = 1 / math.sqrt(query.shape[1]) if scale is None else scale
    _, weights = reference_attention(query, key, value, mask, scale)
    result = {
        "query": np.zeros_like(query),
        "key": np.zeros_like(key),
        "value": np.zeros_like(value),
        "scores": np.zeros_like(weights),
        "weights": np.zeros_like(weights),
    }
    for t, p in enumerate(weights):
        for s in range(len(key)):
            result["weights"][t, s] = math.fsum(upstream[t] * value[s])
            result["value"][s] += p[s] * upstream[t]
        jacobian = np.diag(p) - np.outer(p, p)
        result["scores"][t] = jacobian @ result["weights"][t]
        for s in range(len(key)):
            result["query"][t] += scale * result["scores"][t, s] * key[s]
            result["key"][s] += scale * result["scores"][t, s] * query[t]
    return result
