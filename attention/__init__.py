"""Reference NumPy implementation of attention mechanisms."""

from attention.cross_attention import CrossAttention
from attention.functional import (
    AttentionResult,
    dot_product_scores,
    scaled_dot_product_attention,
    softmax,
)
from attention.masking import (
    causal_mask,
    combine_masks,
    expand_key_padding_mask,
    expand_query_padding_mask,
    padding_mask,
)
from attention.multi_head import MultiHeadAttention
from attention.projections import LinearProjection, QKVProjection
from attention.self_attention import SelfAttention

__version__ = "0.1.0"

__all__ = [
    "AttentionResult",
    "CrossAttention",
    "LinearProjection",
    "MultiHeadAttention",
    "QKVProjection",
    "SelfAttention",
    "causal_mask",
    "combine_masks",
    "dot_product_scores",
    "expand_key_padding_mask",
    "expand_query_padding_mask",
    "padding_mask",
    "scaled_dot_product_attention",
    "softmax",
]
