r"""Numerical gradients by central differences, and measures of gradient errors.

.. math:: \frac{\partial f}{\partial x_i} \approx
          \frac{f(x + h e_i) - f(x - h e_i)}{2 h}

has a truncation error of :math:`h^2 |f'''| / 6` and a rounding error of about
:math:`\varepsilon |f| / h`. Their sum is smallest for
:math:`h \sim (3 \varepsilon |f| / |f'''|)^{1/3}`, which is of order ``1e-5`` in float64.

The module does not depend on the backward passes; it only calls the function to be
differentiated.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_STEP = 1e-5


class GradientError(NamedTuple):
    """Difference between a gradient ``g`` and a reference ``r`` of the same shape.

    Attributes
    ----------
    max_absolute:
        ``max |g - r|``.
    mean_absolute:
        ``mean |g - r|``.
    max_relative:
        ``max |g - r| / max(|g|, |r|, floor * max |r|)``. The floor prevents entries that
        are zero, or nearly zero through cancellation, from dominating the measure. It
        should still not be used alone.
    normalized:
        ``|g - r| / (|g| + |r|)`` with Euclidean norms of the whole arrays, in ``[0, 1]``.
    cosine_similarity:
        Cosine of the angle between ``g`` and ``r``. It is insensitive to a wrong scale and
        therefore supplements the other measures.

    If both arrays are zero, all errors are zero and the similarity is one.
    """

    max_absolute: float
    mean_absolute: float
    max_relative: float
    normalized: float
    cosine_similarity: float


def numerical_gradient(
    function: Callable[[NDArray[np.float64]], float],
    x: ArrayLike,
    step: float = DEFAULT_STEP,
) -> NDArray[np.float64]:
    """Return the central-difference gradient of a scalar ``function`` at ``x``.

    Parameters
    ----------
    function:
        Maps an array with the shape of ``x`` to a scalar. It must not modify or keep its
        argument, which is reused for all evaluations.
    x:
        float64 array. Lower precisions are rejected because the rounding error would
        dominate.
    step:
        Absolute perturbation ``h``. The difference of the two perturbed values that are
        actually representable is used as the denominator.

    Notes
    -----
    Requires ``2 * x.size`` evaluations.
    """
    array = np.asarray(x)
    if array.dtype != np.float64:
        raise TypeError(f"numerical gradients require float64, got {array.dtype}")
    if not (np.isfinite(step) and step > 0):
        raise ValueError(f"step must be positive and finite, got {step}")
    point = array.copy()
    gradient = np.empty_like(point)
    for index in np.ndindex(point.shape):
        original = point[index]
        upper, lower = original + step, original - step
        point[index] = upper
        above = float(function(point))
        point[index] = lower
        below = float(function(point))
        point[index] = original
        gradient[index] = (above - below) / (upper - lower)
    return gradient


def compare_gradients(
    gradient: ArrayLike, reference: ArrayLike, *, floor: float = 1e-3
) -> GradientError:
    """Compare ``gradient`` with ``reference``; both are evaluated in float64."""
    g = np.asarray(gradient, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if g.shape != r.shape:
        raise ValueError(f"shapes differ: {g.shape} and {r.shape}")
    if g.size == 0:
        raise ValueError("cannot compare empty gradients")
    difference = np.abs(g - r)
    magnitude = np.maximum(np.abs(g), np.abs(r))
    denominator = np.maximum(magnitude, floor * np.abs(r).max())
    relative = np.divide(
        difference, denominator, out=np.zeros_like(difference), where=denominator > 0
    )
    norm_g, norm_r = np.linalg.norm(g), np.linalg.norm(r)
    total = norm_g + norm_r
    if norm_g > 0 and norm_r > 0:
        cosine = float(np.sum((g / norm_g) * (r / norm_r)))
    else:
        cosine = 1.0 if total == 0 else 0.0
    return GradientError(
        max_absolute=float(difference.max()),
        mean_absolute=float(difference.mean()),
        max_relative=float(relative.max()),
        normalized=float(np.linalg.norm(g - r) / total) if total > 0 else 0.0,
        cosine_similarity=cosine,
    )
