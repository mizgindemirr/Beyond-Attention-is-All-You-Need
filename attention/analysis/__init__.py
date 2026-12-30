"""Descriptive statistics of attention weights.

All functions take weights of shape ``(..., h, T, S)`` as returned by the multi-head
layers: head axis first, one row per query. They compute in float64 and describe the given
tensor only. Values obtained from random or synthetic weights say nothing about trained
models.
"""

from attention.analysis.entropy import (
    head_entropy,
    normalized_head_entropy,
    row_entropy,
)
from attention.analysis.rank import effective_rank, stable_rank
from attention.analysis.similarity import (
    HeadRedundancy,
    head_cosine_similarity,
    head_divergence,
    head_redundancy,
)

__all__ = [
    "HeadRedundancy",
    "effective_rank",
    "head_cosine_similarity",
    "head_divergence",
    "head_entropy",
    "head_redundancy",
    "normalized_head_entropy",
    "row_entropy",
    "stable_rank",
]
