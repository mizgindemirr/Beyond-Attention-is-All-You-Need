import numpy as np
import pytest

from attention import (
    online_softmax_init,
    online_softmax_merge,
    online_softmax_normalize,
    online_softmax_update,
    softmax,
)

DTYPES = [np.float16, np.float32, np.float64]


def blocks_of(length, sizes):
    """Return slices whose sizes cycle through ``sizes``."""
    result, start, i = [], 0, 0
    while start < length:
        stop = min(start + sizes[i % len(sizes)], length)
        result.append(slice(start, stop))
        start, i = stop, i + 1
    return result


def stream(x, sizes, mask=None):
    state = online_softmax_init(x.shape[:-1], x.dtype)
    for part in blocks_of(x.shape[-1], sizes):
        state = online_softmax_update(
            state, x[..., part], None if mask is None else mask[..., part]
        ).state
    return state


def reference_statistics(x, mask=None):
    """Maximum and log-sum-exp of every row, computed in float64 from the whole row."""
    x = x.astype(np.float64)
    if mask is not None:
        x = np.where(mask, x, -np.inf)
    peak = x.max(axis=-1)
    with np.errstate(invalid="ignore"):
        shifted = np.where(np.isfinite(peak)[..., None], x - peak[..., None], -np.inf)
    with np.errstate(divide="ignore"):
        return peak, peak + np.log(np.exp(shifted).sum(axis=-1))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sizes", [(1,), (7,), (3, 1, 11), (64,), (200,)])
def test_statistics_and_probabilities_do_not_depend_on_the_blocks(dtype, sizes, rng):
    x = (5 * rng.normal(size=(2, 3, 64))).astype(dtype)
    mask = rng.random(x.shape) < 0.6
    mask[0, 1] = False  # a row without keys
    mask[1, 2, :20] = False  # several masked blocks at the start
    mask[1, 0, 30:] = False  # and at the end
    state = stream(x, sizes, mask)
    peak, lse = reference_statistics(x, mask)
    eps = np.finfo(state.maximum.dtype).eps
    assert state.maximum.dtype == (np.float64 if dtype == np.float64 else np.float32)
    np.testing.assert_array_equal(state.maximum, peak)
    np.testing.assert_allclose(state.log_sum_exp, lse, rtol=16 * eps, atol=16 * eps)
    parts = blocks_of(64, sizes)
    p = np.concatenate(
        [online_softmax_normalize(state, x[..., s], mask[..., s]) for s in parts], axis=-1
    )
    assert p.dtype == dtype
    tolerance = 16 * eps + np.finfo(dtype).eps
    np.testing.assert_allclose(p, softmax(x, mask=mask), rtol=0, atol=tolerance)
    assert not p[0, 1].any()


def test_update_follows_the_recurrence_by_hand():
    state = online_softmax_init((), np.float64)
    first = online_softmax_update(state, np.log([1.0, 2.0]))
    np.testing.assert_allclose(first.state, [np.log(2), 1.5])
    np.testing.assert_allclose(first.terms, [0.5, 1.0])
    assert first.rescale == 0.0
    second = online_softmax_update(first.state, np.log([4.0]))
    np.testing.assert_allclose(second.rescale, 0.5)
    np.testing.assert_allclose(second.state, [np.log(4), 1.75])
    third = online_softmax_update(second.state, np.log([1.0]))  # the maximum is kept
    assert third.rescale == 1.0
    np.testing.assert_allclose(third.state.log_sum_exp, np.log(8.0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_and_empty_blocks_leave_the_state_unchanged(dtype, rng):
    x = rng.normal(size=(4, 9)).astype(dtype)
    states = (online_softmax_init((4,), dtype), stream(x, (9,)))
    garbage = np.full((4, 5), np.nan, dtype)
    for state in states:
        for block, mask in (
            (garbage, np.zeros((4, 5), bool)),
            (np.full((4, 5), -np.inf, dtype), None),
            (x[:, :0], None),
        ):
            update = online_softmax_update(state, block, mask)
            np.testing.assert_array_equal(update.state.maximum, state.maximum)
            np.testing.assert_array_equal(update.state.total, state.total)
            np.testing.assert_array_equal(update.rescale, 1.0)
            assert not update.terms.any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_extreme_logits(dtype):
    big = float(np.finfo(dtype).max)
    x = np.array([[-big, 0, big, big], [-big, -big, -big, -big], [0, 0, -big, big]], dtype)
    for sizes in ((1,), (2,), (3,)):
        state = stream(x, sizes)
        np.testing.assert_array_equal(state.total, [2, 4, 1])
        np.testing.assert_array_equal(state.maximum, np.array([big, -big, big], dtype))
        p = online_softmax_normalize(state, x)
        np.testing.assert_array_equal(p, softmax(x))


def test_increasing_logits_rescale_in_every_block():
    x = np.linspace(-700, 700, 5000)
    state = stream(x, (1,))
    np.testing.assert_allclose(state.log_sum_exp, reference_statistics(x)[1], rtol=1e-13)


def test_merge_is_equivalent_to_streaming(rng):
    x = 10 * rng.normal(size=(5, 40))
    mask = rng.random(x.shape) < 0.5
    mask[0] = False
    mask[1, :15] = False
    left, right = stream(x[:, :15], (4,), mask[:, :15]), stream(x[:, 15:], (6,), mask[:, 15:])
    for merged in (online_softmax_merge(left, right), online_softmax_merge(right, left)):
        for a, b in zip(merged, stream(x, (40,), mask)):
            np.testing.assert_allclose(a, b, rtol=1e-14)


def test_inputs_are_not_modified(rng):
    x, mask = rng.normal(size=(3, 8)), rng.random((3, 8)) < 0.5
    state = stream(x, (8,))
    copies = [a.copy() for a in (x, mask, *state)]
    online_softmax_update(state, 9 + x, mask)
    online_softmax_normalize(state, x, mask)
    for a, b in zip((x, mask, *state), copies):
        np.testing.assert_array_equal(a, b)


def test_state_size_is_independent_of_the_stream():
    state = stream(np.zeros((3, 1000), np.float32), (10,))
    assert state.nbytes == 2 * 3 * 4


def test_invalid_arguments():
    state = online_softmax_init((2,), np.float32)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="undefined"):
            online_softmax_update(state, np.array([[bad], [0]], np.float32))
    with pytest.raises(TypeError, match="requires a state"):
        online_softmax_update(state, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="block must have shape"):
        online_softmax_update(state, np.zeros((3, 3), np.float32))
    with pytest.raises(TypeError):
        online_softmax_init((2,), np.int64)
    with pytest.raises(TypeError, match="boolean"):
        online_softmax_update(state, np.zeros((2, 3), np.float32), np.ones((2, 3)))
