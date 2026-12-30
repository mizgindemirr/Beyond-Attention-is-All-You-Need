"""Ring-buffer cache for causal sliding-window attention.

With a causal window of ``w`` tokens, query ``t`` attends to the keys ``t - w + 1 <= s <= t``. Older
tokens can never be used again, so ``w`` slots suffice for sequences of any length.

Physical and absolute positions
-------------------------------
The ``i``-th token appended since the last reset has the *absolute position*
``start_position + i`` and is stored in the *slot* ``i mod w``, where it replaces the token
``i - w``. Slots are an implementation detail: as soon as the buffer has wrapped, their order is not
the order of the tokens. :meth:`SlidingKVCache.chronological` restores that order, and
:attr:`SlidingKVCache.slot_positions` maps slots to absolute positions.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from attention._numerics import BoolArray, FloatArray
from attention.cache import KVStorage, read_only, validate_position


class SlidingKVCache(KVStorage):
    """Cache of the last ``window_size`` tokens in buffers of constant size.

    There is no truncation: the tokens that would return to the window have been overwritten.

    Parameters
    ----------
    batch_size, num_kv_heads, d_k, d_v, dtype, start_position:
        As for :class:`~attention.KVCache`.
    window_size:
        Causal window ``w``, the current token included. It is also the capacity.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        d_k: int,
        d_v: int,
        *,
        window_size: int,
        dtype: DTypeLike = np.float32,
        start_position: int = 0,
    ) -> None:
        super().__init__(batch_size, num_kv_heads, d_k, d_v, window_size, dtype, start_position)
        self._count = 0  # tokens appended since the last reset

    @property
    def window_size(self) -> int:
        """The window ``w``; equal to :attr:`capacity`."""
        return self.capacity

    @property
    def length(self) -> int:
        """Number of stored tokens, at most ``w``."""
        return min(self._count, self.capacity)

    @property
    def evicted(self) -> int:
        """Number of tokens that have left the window since the last reset."""
        return self._count - self.length

    @property
    def position(self) -> int:
        """Absolute position that the next token will get."""
        return self._start + self._count

    @property
    def positions(self) -> NDArray[np.int64]:
        """Absolute positions of the stored tokens in chronological order."""
        return np.arange(self.position - self.length, self.position, dtype=np.int64)

    @property
    def slot_positions(self) -> NDArray[np.int64]:
        """Absolute position of the token in each used slot, in physical order."""
        slots = np.arange(self.length)
        return self._start + self.evicted + (slots - self.evicted) % self.capacity

    def append(
        self, key: ArrayLike, value: ArrayLike, key_padding_mask: ArrayLike | None = None
    ) -> None:
        """Store ``m`` new tokens and evict those that leave the window.

        The arguments are those of :meth:`attention.KVCache.append`. Of a chunk that is longer than
        the window only the last ``w`` tokens are written. If an error is raised, the cache is
        unchanged.
        """
        k, v, valid = self._checked(key, value, key_padding_mask)
        tokens = k.shape[2]
        kept = min(tokens, self.capacity)
        slot = (self._count + tokens - kept) % self.capacity
        first = min(kept, self.capacity - slot)  # tokens before the end of the buffer
        middle = tokens - kept + first
        for target, source in (
            (slice(slot, slot + first), slice(tokens - kept, middle)),
            (slice(0, kept - first), slice(middle, tokens)),
        ):
            self._keys[:, :, target] = k[:, :, source]
            self._values[:, :, target] = v[:, :, source]
            self._valid[:, target] = valid[:, source]
        self._count += tokens

    def physical(self) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Return read-only views of keys, values and validity in the order of the slots.

        Attention does not depend on the order of the keys, so a single query can use the buffers
        without rearranging them. The views change with the next append.
        """
        used = slice(0, self.length)
        return (
            read_only(self._keys[:, :, used]),
            read_only(self._values[:, :, used]),
            read_only(self._valid[:, used]),
        )

    def chronological(self, count: int | None = None) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Return keys, values and validity of the last ``count`` tokens, oldest first.

        ``count`` defaults to all stored tokens. The arrays are read-only views if the tokens are
        contiguous in the buffers, otherwise copies.
        """
        size = self.length if count is None else count
        if not 0 <= size <= self.length:
            raise ValueError(f"count must lie in [0, {self.length}], got {size}")
        slot = (self._count - size) % self.capacity
        first = min(size, self.capacity - slot)

        def ordered(buffer: NDArray, axis: int) -> NDArray:
            lead = (slice(None),) * axis
            head = buffer[(*lead, slice(slot, slot + first))]
            if first == size:
                return read_only(head)
            return np.concatenate((head, buffer[(*lead, slice(0, size - first))]), axis=axis)

        return ordered(self._keys, 2), ordered(self._values, 2), ordered(self._valid, 1)

    def reset(self, start_position: int = 0) -> None:
        """Forget all tokens and restart at ``start_position``."""
        self._start = validate_position(start_position)
        self._count = 0

    def snapshot(self, tokens: int) -> Callable[[], None]:
        """Return a function that undoes the next append of ``tokens`` tokens. Not public.

        Copies the slots that the append will overwrite.
        """
        count = self._count
        slots = np.arange(count, count + min(tokens, self.capacity)) % self.capacity
        saved = (self._keys[:, :, slots], self._values[:, :, slots], self._valid[:, slots])

        def undo() -> None:
            self._keys[:, :, slots], self._values[:, :, slots], self._valid[:, slots] = saved
            self._count = count

        return undo
