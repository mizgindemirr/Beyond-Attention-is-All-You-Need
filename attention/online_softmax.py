r"""Online (streaming) computation of the softmax normaliser.

For logits that arrive in blocks :math:`x^{(1)}, x^{(2)}, \dots` the state after ``b`` blocks is

.. math:: c_b = \max_{i \le b} \max x^{(i)}, \qquad
          s_b = \sum_{i \le b} \sum_j e^{x^{(i)}_j - c_b} .

A new block updates it without access to earlier logits (Milakov and Gimelshein, 2018):

.. math:: c_{b} = \max(c_{b-1}, \max x^{(b)}), \qquad
          \alpha_b = e^{c_{b-1} - c_{b}}, \qquad
          s_{b} = \alpha_b s_{b-1} + \sum_j e^{x^{(b)}_j - c_{b}} .

``alpha`` is the *rescaling factor*. Every sum of the form ``sum_i exp(x_i - c) v_i`` is updated
by the same factor, which is what blockwise attention relies on.

The statistics take one pass and constant memory per row. The normalised probabilities do
not: ``p_i = exp(x_i - c) / s`` needs the final state, so no probability is known before the last
block has been read. Producing them takes a second pass over the logits, which must be stored
or recomputed; see :func:`online_softmax_normalize`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._numerics import (
    FloatArray,
    accumulation_dtype,
    as_float_array,
    validate_dtype,
)
from attention.masking import as_mask, broadcast_mask


class SoftmaxState(NamedTuple):
    """Running statistics of one softmax per row; arrays of shape ``(...)``.

    Attributes
    ----------
    maximum:
        Largest admissible logit ``c`` seen so far, ``-inf`` if there was none.
    total:
        ``s = sum(exp(x - c))``. At least one, or zero if there was no admissible logit.
    """

    maximum: FloatArray
    total: FloatArray

    @property
    def log_sum_exp(self) -> FloatArray:
        """``log(sum(exp(x))) = c + log(s)``; ``-inf`` for rows without admissible logits."""
        with np.errstate(divide="ignore"):
            return self.maximum + np.log(self.total)

    @property
    def nbytes(self) -> int:
        """Size of both arrays in bytes."""
        return self.maximum.nbytes + self.total.nbytes


class OnlineSoftmaxUpdate(NamedTuple):
    """Result of :func:`online_softmax_update`.

    ``rescale`` ``(...)`` is the factor for sums accumulated before this block, and ``terms``
    ``(..., n)`` are the unnormalised summands ``exp(x - c)`` of the block, zero where masked.
    """

    state: SoftmaxState
    rescale: FloatArray
    terms: FloatArray


def online_softmax_init(shape: tuple[int, ...], dtype: DTypeLike) -> SoftmaxState:
    """Return the state of ``shape`` independent rows before the first block.

    ``dtype`` is the dtype of the logits. For float16 the state is kept in float32.
    """
    work = accumulation_dtype(validate_dtype(dtype, "dtype"))
    return SoftmaxState(np.full(shape, -np.inf, work), np.zeros(shape, work))


def online_softmax_update(
    state: SoftmaxState, block: ArrayLike, mask: ArrayLike | None = None
) -> OnlineSoftmaxUpdate:
    """Add a block of logits ``(..., n)`` to ``state`` ``(...)``.

    Parameters
    ----------
    state:
        Previous state. It is not modified.
    block:
        Logits; ``n`` may differ between calls and may be zero. ``-inf`` is equivalent to a
        masked entry.
    mask:
        Boolean array broadcastable to ``block``; ``True`` keeps an entry. Masked logits may
        hold any value. A row whose entries are all masked keeps its state exactly.

    Raises
    ------
    ValueError
        If an unmasked logit is NaN or ``+inf``.

    Notes
    -----
    Time and memory ``O(N)`` for ``N = block.size``, independent of the length seen so far.
    """
    work = _prepare(state, block, mask)
    maximum, total, rescale = accumulate(work, state.maximum, state.total)
    return OnlineSoftmaxUpdate(SoftmaxState(maximum, total), rescale, work)


def online_softmax_merge(first: SoftmaxState, second: SoftmaxState) -> SoftmaxState:
    """Combine the states of two disjoint sets of logits.

    Merging is associative and commutative up to rounding, so parts of a stream can be
    processed independently.
    """
    maximum = np.maximum(first.maximum, second.maximum)
    total = rescaling_factor(first.maximum, maximum) * first.total
    total += rescaling_factor(second.maximum, maximum) * second.total
    return SoftmaxState(maximum, total)


def online_softmax_normalize(
    state: SoftmaxState, block: ArrayLike, mask: ArrayLike | None = None
) -> FloatArray:
    """Return the probabilities ``exp(x - c) / s`` of a block, given the *final* state.

    This is the second pass. ``block`` and ``mask`` must be those passed to the updates. The
    result has the dtype of the block; rows without admissible logits are zero.
    """
    work = _prepare(state, block, mask)
    normalize(work, state)
    return work.astype(np.asarray(block).dtype, copy=False)


# In-place arithmetic shared with blockwise attention. Not part of the public interface.


def rescaling_factor(previous: FloatArray, maximum: FloatArray) -> FloatArray:
    """Return ``exp(previous - maximum)`` for ``previous <= maximum``.

    The factor is one if the maximum did not change, also if both are ``-inf``, for which the
    difference would be NaN. It is zero if the first admissible logit has just appeared.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.where(previous == maximum, maximum.dtype.type(1), np.exp(previous - maximum))


def accumulate(
    logits: FloatArray, maximum: FloatArray, total: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Overwrite ``logits`` with ``exp(logits - c)``; return ``(c, s, rescale)``.

    ``logits`` ``(..., n)`` must hold ``-inf`` at excluded entries.
    """
    peak = logits.max(axis=-1, initial=-np.inf)
    updated = np.maximum(maximum, peak)
    rescale = rescaling_factor(maximum, updated)
    exponentiate(logits, updated)
    return updated, rescale * total + logits.sum(axis=-1), rescale


def exponentiate(logits: FloatArray, maximum: FloatArray) -> None:
    """Overwrite ``logits`` with ``exp(logits - maximum)``, zero for empty rows."""
    # Overflow in the shift yields -inf, whose exponential is the correct limit 0.
    with np.errstate(over="ignore", under="ignore"):
        logits -= np.where(maximum == -np.inf, 0.0, maximum)[..., np.newaxis]
        np.exp(logits, out=logits)


def normalize(logits: FloatArray, state: SoftmaxState) -> None:
    """Overwrite ``logits`` with the probabilities under the final ``state``."""
    exponentiate(logits, state.maximum)
    with np.errstate(under="ignore"):
        logits /= safe_divisor(state.total)[..., np.newaxis]


def safe_divisor(total: FloatArray) -> FloatArray:
    """Replace the zero totals of empty rows by one."""
    return np.where(total == 0.0, total.dtype.type(1), total)


def _prepare(state: SoftmaxState, block: ArrayLike, mask: ArrayLike | None) -> FloatArray:
    """Validate a block and return a copy with ``-inf`` at masked entries."""
    logits = as_float_array(block, "block")
    work_dtype = accumulation_dtype(logits.dtype)
    if state.maximum.dtype != work_dtype:
        raise TypeError(
            f"a block of dtype {logits.dtype} requires a state of dtype {work_dtype}, "
            f"got {state.maximum.dtype}"
        )
    if logits.ndim == 0 or logits.shape[:-1] != state.maximum.shape:
        raise ValueError(
            f"block must have shape (*{state.maximum.shape}, n), got {logits.shape}"
        )
    support = np.True_ if mask is None else broadcast_mask(mask, logits.shape)
    if np.any(support & ~(logits < np.inf)):  # NaN < inf is False
        raise ValueError("softmax is undefined for unmasked NaN or +inf logits")
    work = logits.astype(work_dtype, copy=True)
    if mask is not None:
        np.copyto(work, -np.inf, where=~as_mask(mask))
    return work
