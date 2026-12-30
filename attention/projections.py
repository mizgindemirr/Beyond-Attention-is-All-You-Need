"""Linear projections producing queries, keys and values.

Row vectors are used throughout, matching the notation of Vaswani et al. (2017):
``Q = X W_Q`` with ``X`` of shape ``(..., T, d_in)`` and ``W_Q`` of shape ``(d_in, d_out)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import (
    FloatArray,
    accumulation_dtype,
    as_float_array,
    require_finite,
    require_same_dtype,
    round_result,
    validate_dtype,
)


@dataclass(frozen=True, eq=False)
class LinearProjection:
    r"""Affine map :math:`Y = X W + b`.

    Attributes
    ----------
    weight:
        Finite array of shape ``(d_in, d_out)``.
    bias:
        Optional finite array of shape ``(d_out,)`` with the dtype of ``weight``.

    The arrays are validated once and referenced, not copied. They must not be modified
    afterwards.
    """

    weight: FloatArray
    bias: FloatArray | None = None

    def __post_init__(self) -> None:
        weight = as_float_array(self.weight, "weight")
        if weight.ndim != 2 or 0 in weight.shape:
            raise ValueError(
                f"weight must have non-empty shape (d_in, d_out), got {weight.shape}"
            )
        require_finite(weight, "weight")
        object.__setattr__(self, "weight", weight)
        if self.bias is not None:
            bias = as_float_array(self.bias, "bias")
            require_same_dtype(weight=weight, bias=bias)
            if bias.shape != (weight.shape[1],):
                raise ValueError(
                    f"bias must have shape ({weight.shape[1]},), got {bias.shape}"
                )
            require_finite(bias, "bias")
            object.__setattr__(self, "bias", bias)

    @classmethod
    def initialize(
        cls,
        d_in: int,
        d_out: int,
        rng: np.random.Generator,
        *,
        bias: bool = False,
        dtype: DTypeLike = np.float32,
    ) -> LinearProjection:
        """Create a projection with Glorot-uniform weights and, optionally, zero bias.

        Weights are drawn from ``U(-a, a)`` with ``a = sqrt(6 / (d_in + d_out))``. They
        are sampled in float64 and then rounded to ``dtype``, so one seed yields the
        same parameters, up to rounding, in every precision.
        """
        resolved = validate_dtype(dtype, "dtype")
        if d_in < 1 or d_out < 1:
            raise ValueError(f"dimensions must be positive, got {d_in} and {d_out}")
        limit = math.sqrt(6.0 / (d_in + d_out))
        weight = rng.uniform(-limit, limit, size=(d_in, d_out)).astype(resolved)
        return cls(weight, np.zeros(d_out, dtype=resolved) if bias else None)

    @property
    def d_in(self) -> int:
        """Input feature dimension."""
        return self.weight.shape[0]

    @property
    def d_out(self) -> int:
        """Output feature dimension."""
        return self.weight.shape[1]

    @property
    def num_parameters(self) -> int:
        """Number of weights and biases."""
        return self.weight.size + (0 if self.bias is None else self.bias.size)

    def __call__(self, x: ArrayLike) -> FloatArray:
        """Project ``x`` of shape ``(..., L, d_in)`` to ``(..., L, d_out)``.

        ``x`` must share the dtype of the weights. float16 is accumulated in float32
        and rounded once. Time ``O(B * L * d_in * d_out)``, memory
        ``O(B * L * d_out)``.
        """
        inputs = as_float_array(x, "x")
        dtype = require_same_dtype(x=inputs, weight=self.weight)
        if inputs.ndim < 2 or inputs.shape[-1] != self.d_in:
            raise ValueError(
                f"x must have shape (..., length, {self.d_in}), got {inputs.shape}"
            )
        require_finite(inputs, "x")
        work_dtype = accumulation_dtype(dtype)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            projected = np.matmul(
                inputs.astype(work_dtype, copy=False),
                self.weight.astype(work_dtype, copy=False),
            )
            if self.bias is not None:
                projected += self.bias
        return round_result(projected, dtype, "projection")


@dataclass(frozen=True, eq=False)
class QKVProjection:
    """The three independent projections ``W_Q``, ``W_K`` and ``W_V``.

    ``query`` maps to ``d_k``; ``key`` maps to ``d_k``; ``value`` maps to ``d_v``. Keys
    and values are computed from the same source, so their input dimensions agree.
    """

    query: LinearProjection
    key: LinearProjection
    value: LinearProjection

    def __post_init__(self) -> None:
        require_same_dtype(
            query=self.query.weight, key=self.key.weight, value=self.value.weight
        )
        if self.query.d_out != self.key.d_out:
            raise ValueError(
                "query and key projections must share the output dimension d_k, "
                f"got {self.query.d_out} and {self.key.d_out}"
            )
        if self.key.d_in != self.value.d_in:
            raise ValueError(
                "key and value projections must share the input dimension, "
                f"got {self.key.d_in} and {self.value.d_in}"
            )

    @classmethod
    def initialize(
        cls,
        d_query: int,
        d_source: int,
        d_k: int,
        d_v: int,
        rng: np.random.Generator,
        *,
        bias: bool = False,
        dtype: DTypeLike = np.float32,
    ) -> QKVProjection:
        """Create Glorot-initialised projections, drawing ``W_Q, W_K, W_V`` in order."""
        return cls(
            query=LinearProjection.initialize(d_query, d_k, rng, bias=bias, dtype=dtype),
            key=LinearProjection.initialize(d_source, d_k, rng, bias=bias, dtype=dtype),
            value=LinearProjection.initialize(d_source, d_v, rng, bias=bias, dtype=dtype),
        )

    @property
    def num_parameters(self) -> int:
        """Number of weights and biases."""
        return sum(p.num_parameters for p in (self.query, self.key, self.value))

    def __call__(
        self, x: ArrayLike, source: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(x W_Q, source W_K, source W_V)``."""
        return self.query(x), self.key(source), self.value(source)
