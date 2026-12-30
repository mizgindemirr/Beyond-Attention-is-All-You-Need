"""Key/value cache for incremental causal attention.

The keys and values of past tokens do not depend on later tokens. A cache stores them, so that a new
token needs only its own projections, see :mod:`attention.decoding`.

Layout
------
Keys have shape ``(B, g, C, d_k)`` and values ``(B, g, C, d_v)`` for ``g`` key/value heads and a
*capacity* of ``C`` tokens, of which the first ``L`` (the *length*) are in use. The two are
different memory quantities: ``nbytes`` is ``B*g*L*(d_k + d_v)`` elements, ``allocated_nbytes`` the
same with ``C``.

Positions
---------
All sequences of a batch advance together: one token slot per sequence and step. The slot ``i``
holds the absolute position ``start_position + i``. Sequences of different lengths are padded on
either side, and a boolean mask per slot records which tokens are real. Padding occupies memory.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from attention._numerics import (
    BoolArray,
    FloatArray,
    as_float_array,
    require_finite,
    validate_dtype,
)
from attention.masking import as_mask


class KVStorage:
    """Buffers, shapes and validation shared by the caches of the package. Not public."""

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        d_k: int,
        d_v: int,
        capacity: int,
        dtype: DTypeLike,
        start_position: int,
    ) -> None:
        self._dtype = validate_dtype(dtype, "dtype")
        batch, heads, key_width, value_width, slots = (
            _positive(value, name)
            for value, name in (
                (batch_size, "batch_size"),
                (num_kv_heads, "num_kv_heads"),
                (d_k, "d_k"),
                (d_v, "d_v"),
                (capacity, "capacity"),
            )
        )
        self._start = validate_position(start_position)
        self._keys = np.empty((batch, heads, slots, key_width), self._dtype)
        self._values = np.empty((batch, heads, slots, value_width), self._dtype)
        self._valid = np.empty((batch, slots), np.bool_)

    @property
    def batch_size(self) -> int:
        """Number of sequences ``B``."""
        return self._keys.shape[0]

    @property
    def num_kv_heads(self) -> int:
        """Number of stored key/value heads ``g``."""
        return self._keys.shape[1]

    @property
    def d_k(self) -> int:
        """Key dimension per head."""
        return self._keys.shape[3]

    @property
    def d_v(self) -> int:
        """Value dimension per head."""
        return self._values.shape[3]

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the stored keys and values."""
        return self._dtype

    @property
    def capacity(self) -> int:
        """Number of allocated token slots ``C``."""
        return self._keys.shape[2]

    @property
    def length(self) -> int:
        """Number of stored tokens ``L``, padding included."""
        raise NotImplementedError

    @property
    def start_position(self) -> int:
        """Absolute position of the first token appended after creation or reset."""
        return self._start

    @property
    def token_nbytes(self) -> int:
        """Bytes of the keys and values of one token slot of the whole batch."""
        width = self.d_k + self.d_v
        return self.batch_size * self.num_kv_heads * width * self._dtype.itemsize

    @property
    def nbytes(self) -> int:
        """Logical size: bytes of the keys and values of the stored tokens."""
        return self.length * self.token_nbytes

    @property
    def allocated_nbytes(self) -> int:
        """Physical size: bytes of the key and value buffers, unused slots included."""
        return self._keys.nbytes + self._values.nbytes

    @property
    def mask_nbytes(self) -> int:
        """Bytes of the validity mask, one per allocated slot and sequence."""
        return self._valid.nbytes

    def _checked(
        self, key: ArrayLike, value: ArrayLike, key_padding_mask: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Validate new tokens completely, so that a failing append changes nothing."""
        k, v = as_float_array(key, "key"), as_float_array(value, "value")
        for name, array, width in (("key", k, self.d_k), ("value", v, self.d_v)):
            if array.dtype != self._dtype:
                raise TypeError(f"{name} has dtype {array.dtype}, the cache {self._dtype}")
            expected = (self.batch_size, self.num_kv_heads, width)
            if array.ndim != 4 or (*array.shape[:2], array.shape[3]) != expected:
                raise ValueError(
                    f"{name} must have shape ({expected[0]}, {expected[1]}, tokens, {width}), "
                    f"got {array.shape}"
                )
        tokens = k.shape[2]
        if v.shape[2] != tokens:
            raise ValueError(f"got {tokens} keys and {v.shape[2]} values")
        require_finite(k, "key")
        require_finite(v, "value")
        shape = (self.batch_size, tokens)
        if key_padding_mask is None:
            return k, v, np.broadcast_to(np.True_, shape)
        valid = as_mask(key_padding_mask, "key_padding_mask")
        if valid.shape != shape:
            raise ValueError(f"key_padding_mask must have shape {shape}, got {valid.shape}")
        return k, v, valid


class KVCache(KVStorage):
    """Cache of all past tokens with a preallocated, optionally growing capacity.

    Appending ``m`` tokens copies ``m`` tokens into free slots. Only a growing cache that is full
    allocates new buffers, of ``growth_factor`` times the capacity, and copies the stored tokens.
    With a factor ``f > 1``, appending ``N`` tokens one at a time then copies fewer than
    ``N * f / (f - 1)`` old tokens in total: amortised constant work per token, instead of
    ``O(N^2)`` for concatenation. During a reallocation both generations of buffers exist.

    Parameters
    ----------
    batch_size, num_kv_heads, d_k, d_v:
        ``B``, ``g`` and the dimensions *per head*.
    capacity:
        Number of token slots to allocate.
    growth_factor:
        ``None`` for a fixed capacity: exceeding it raises ``ValueError``. Otherwise the factor of
        the geometric growth, greater than one.
    dtype:
        Storage dtype.
    start_position:
        Absolute position of the first token.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        d_k: int,
        d_v: int,
        *,
        capacity: int,
        growth_factor: float | None = None,
        dtype: DTypeLike = np.float32,
        start_position: int = 0,
    ) -> None:
        if growth_factor is not None and not 1.0 < growth_factor < math.inf:
            raise ValueError(f"growth_factor must be finite and exceed 1, got {growth_factor}")
        super().__init__(batch_size, num_kv_heads, d_k, d_v, capacity, dtype, start_position)
        self._growth_factor = growth_factor
        self._length = 0

    @property
    def growth_factor(self) -> float | None:
        """Factor of the geometric growth, or ``None`` for a fixed capacity."""
        return self._growth_factor

    @property
    def length(self) -> int:
        """Number of stored tokens ``L``, padding included."""
        return self._length

    @property
    def position(self) -> int:
        """Absolute position that the next token will get."""
        return self._start + self._length

    @property
    def positions(self) -> NDArray[np.int64]:
        """Absolute positions ``(L,)`` of the stored tokens."""
        return np.arange(self._start, self.position, dtype=np.int64)

    @property
    def keys(self) -> FloatArray:
        """Read-only view ``(B, g, L, d_k)`` of the stored keys.

        Like :attr:`values` and :attr:`valid` it is only meaningful until the cache is modified:
        truncated or reset slots are overwritten by later tokens, and growth replaces the buffers.
        """
        return read_only(self._keys[:, :, : self._length])

    @property
    def values(self) -> FloatArray:
        """Read-only view ``(B, g, L, d_v)`` of the stored values."""
        return read_only(self._values[:, :, : self._length])

    @property
    def valid(self) -> BoolArray:
        """Read-only view ``(B, L)``, ``True`` for real tokens and ``False`` for padding."""
        return read_only(self._valid[:, : self._length])

    @property
    def valid_lengths(self) -> NDArray[np.int64]:
        """Number of real tokens of every sequence, shape ``(B,)``."""
        return self.valid.sum(axis=-1, dtype=np.int64)

    def append(
        self, key: ArrayLike, value: ArrayLike, key_padding_mask: ArrayLike | None = None
    ) -> None:
        """Store the keys ``(B, g, m, d_k)`` and values ``(B, g, m, d_v)`` of ``m`` new tokens.

        They must have the dtype of the cache. ``key_padding_mask`` ``(B, m)`` is ``True`` for real
        tokens. All arguments are validated first: if an error is raised, the cache is unchanged.
        """
        k, v, valid = self._checked(key, value, key_padding_mask)
        stop = self._length + k.shape[2]
        if stop > self.capacity:
            if self._growth_factor is None:
                raise ValueError(
                    f"cache overflow: {stop} tokens exceed the fixed capacity {self.capacity}"
                )
            self.reserve(max(stop, math.ceil(self.capacity * self._growth_factor)))
        self._keys[:, :, self._length : stop] = k
        self._values[:, :, self._length : stop] = v
        self._valid[:, self._length : stop] = valid
        self._length = stop

    def reserve(self, capacity: int) -> None:
        """Reallocate the buffers for at least ``capacity`` tokens and keep the stored ones.

        Works for fixed caches as well. Does nothing if the capacity suffices.
        """
        slots = _positive(capacity, "capacity")
        if slots <= self.capacity:
            return
        old = (self._keys, self._values, self._valid)
        new = tuple(
            np.empty((*a.shape[:axis], slots, *a.shape[axis + 1 :]), a.dtype)
            for a, axis in zip(old, (2, 2, 1))
        )
        new[0][:, :, : self._length] = self._keys[:, :, : self._length]
        new[1][:, :, : self._length] = self._values[:, :, : self._length]
        new[2][:, : self._length] = self._valid[:, : self._length]
        self._keys, self._values, self._valid = new

    def truncate(self, length: int) -> None:
        """Keep the first ``length`` tokens and forget the others. The capacity is unchanged."""
        size = operator.index(length)
        if not 0 <= size <= self._length:
            raise ValueError(f"length must lie in [0, {self._length}], got {size}")
        self._length = size

    def reset(self, start_position: int = 0) -> None:
        """Forget all tokens and restart at ``start_position``. The capacity is unchanged."""
        self._start = validate_position(start_position)
        self._length = 0

    def snapshot(self, tokens: int) -> Callable[[], None]:
        """Return a function that undoes the next append of ``tokens`` tokens. Not public."""
        length = self._length
        return lambda: self.truncate(length)


def _positive(value: int, name: str) -> int:
    result = operator.index(value)
    if result < 1:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def validate_position(value: int) -> int:
    result = operator.index(value)
    if result < 0:
        raise ValueError(f"start_position must be non-negative, got {result}")
    return result


def read_only(view: NDArray) -> NDArray:
    view.flags.writeable = False
    return view
