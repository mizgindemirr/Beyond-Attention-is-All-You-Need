"""Descriptive statistics of attention weights and their gradients.

The weight statistics take arrays of shape ``(..., h, T, S)`` as returned by the multi-head
layers: head axis first, one row per query. All functions compute in float64 and describe
the given arrays only. Values obtained from random or synthetic weights say nothing about trained
models.
"""

from attention.analysis.entropy import (
    head_entropy,
    normalized_head_entropy,
    row_entropy,
)
from attention.analysis.gradients import (
    gradient_transmission,
    head_gradient_norms,
    head_gradient_redundancy,
    head_gradient_similarity,
    participation_ratio,
    position_norms,
    softmax_jacobian_norm,
    split_head_parameters,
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
    "gradient_transmission",
    "head_cosine_similarity",
    "head_divergence",
    "head_entropy",
    "head_gradient_norms",
    "head_gradient_redundancy",
    "head_gradient_similarity",
    "head_redundancy",
    "normalized_head_entropy",
    "participation_ratio",
    "position_norms",
    "row_entropy",
    "softmax_jacobian_norm",
    "split_head_parameters",
    "stable_rank",
]
