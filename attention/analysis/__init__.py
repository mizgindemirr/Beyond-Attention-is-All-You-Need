"""Descriptive statistics of attention weights and their gradients.

The weight statistics take arrays of shape ``(..., h, T, S)`` as returned by the multi-head
layers: head axis first, one row per query. All functions compute in float64 and describe
the given arrays only. Values obtained from random or synthetic weights say nothing about trained
models.

:mod:`attention.analysis.pretrained` applies them to pretrained models. It is not imported here,
because it is the only module of the package with optional dependencies.
"""

from attention.analysis.ablation import (
    log_softmax,
    prediction_divergence,
    remove_head_outputs,
    select_heads,
    token_losses,
)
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
from attention.analysis.patterns import (
    attention_distance,
    attention_on_targets,
    continuation_targets,
    first_token_targets,
    local_targets,
    max_probability,
    previous_token_targets,
    repeated_token_targets,
    uniform_attention,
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
    "attention_distance",
    "attention_on_targets",
    "continuation_targets",
    "effective_rank",
    "first_token_targets",
    "gradient_transmission",
    "head_cosine_similarity",
    "head_divergence",
    "head_entropy",
    "head_gradient_norms",
    "head_gradient_redundancy",
    "head_gradient_similarity",
    "head_redundancy",
    "local_targets",
    "log_softmax",
    "max_probability",
    "normalized_head_entropy",
    "participation_ratio",
    "position_norms",
    "prediction_divergence",
    "previous_token_targets",
    "remove_head_outputs",
    "repeated_token_targets",
    "row_entropy",
    "select_heads",
    "softmax_jacobian_norm",
    "split_head_parameters",
    "stable_rank",
    "token_losses",
    "uniform_attention",
]
