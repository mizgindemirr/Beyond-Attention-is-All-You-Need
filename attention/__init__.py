"""Reference NumPy implementation of attention mechanisms."""

from attention.blockwise import BlockwiseAttention, BlockwiseResult, blockwise_attention
from attention.cache import KVCache
from attention.cross_attention import CrossAttention
from attention.decoding import CachedAttention, CachedAttentionResult
from attention.functional import (
    AttentionResult,
    dot_product_scores,
    scaled_dot_product_attention,
    softmax,
)
from attention.grouped_query import GroupedQueryAttention, kv_head_assignment
from attention.masking import (
    causal_mask,
    combine_masks,
    expand_key_padding_mask,
    expand_query_padding_mask,
    padding_mask,
)
from attention.multi_head import MultiHeadAttention
from attention.multi_query import MultiQueryAttention
from attention.online_softmax import (
    OnlineSoftmaxUpdate,
    SoftmaxState,
    online_softmax_init,
    online_softmax_merge,
    online_softmax_normalize,
    online_softmax_update,
)
from attention.projections import LinearProjection, QKVProjection
from attention.self_attention import SelfAttention
from attention.sliding_cache import SlidingKVCache
from attention.sliding_window import (
    SlidingWindowAttention,
    band_to_dense,
    sliding_window_attention,
    sliding_window_attention_dense,
    sliding_window_mask,
)

__version__ = "0.1.0"

__all__ = [
    "AttentionResult",
    "BlockwiseAttention",
    "BlockwiseResult",
    "CachedAttention",
    "CachedAttentionResult",
    "CrossAttention",
    "GroupedQueryAttention",
    "KVCache",
    "LinearProjection",
    "MultiHeadAttention",
    "MultiQueryAttention",
    "OnlineSoftmaxUpdate",
    "QKVProjection",
    "SelfAttention",
    "SlidingKVCache",
    "SlidingWindowAttention",
    "SoftmaxState",
    "band_to_dense",
    "blockwise_attention",
    "causal_mask",
    "combine_masks",
    "dot_product_scores",
    "expand_key_padding_mask",
    "expand_query_padding_mask",
    "kv_head_assignment",
    "online_softmax_init",
    "online_softmax_merge",
    "online_softmax_normalize",
    "online_softmax_update",
    "padding_mask",
    "scaled_dot_product_attention",
    "sliding_window_attention",
    "sliding_window_attention_dense",
    "sliding_window_mask",
    "softmax",
]
