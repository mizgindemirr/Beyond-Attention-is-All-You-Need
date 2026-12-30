r"""Learning key-value retrieval with manual gradients and plain SGD.

Task
----
A sequence consists of ``N = 8`` pair tokens followed by one query token. A pair token is the
concatenation of a one-hot key (``K = 16``) and a one-hot value (``V = 8``); the query token holds
one of the keys of the sequence and no value. The label is the value that belongs to the
queried key *in this sequence*. Keys within a sequence are distinct, values are drawn anew for
every sequence, and the queried position is uniform. There are no position encodings.

Model
-----
One causal attention layer without bias (``d = K + V = 24``, four heads, ``d_k = d_v = 8``)
including ``W_O``. The last ``V`` coordinates of the output at the query position are the logits.
The loss is the mean cross-entropy. Parameters are updated by ``W <- W - eta dL/dW`` only. The
learning rate was chosen among 0.3, 1 and 3 with seed 100, which is not one of the reported seeds.

Splits
------
For every key one value is held out: these 16 combinations never occur in training or
validation sequences, neither as target nor as distractor. Training and validation sequences
are disjoint. The ``held_out`` set consists of sequences whose *target* is a held-out combination.
A model that memorises key-value associations scores zero there.

Controls against shortcuts
--------------------------
untrained       accuracy of the initial weights
constant        the best constant prediction on the validation set
bag_of_values   most frequent value of the sequence: the best prediction without the query
blind           the same training with the query key removed from all sequences
redirected      trained model, but the query is replaced by another key of the sequence.
                ``redirected_new`` scores the answer against the value of the new key,
                ``redirected_old`` against the original label.
visible window  sliding-window attention with ``W = 5`` sees the last four pairs only. If the
                target is outside, the best guess is one of the seven values allowed for the
                key, which gives the ceiling ``1/2 + 1/2 * 1/7 = 0.571``.

Run ``python -m experiments.learning_experiment`` from the repository root.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from attention import (
    BlockwiseAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    SlidingWindowAttention,
)
from attention.backward import (
    LayerGradients,
    blockwise_layer_backward,
    blockwise_layer_forward,
    grouped_query_attention_backward,
    grouped_query_attention_forward,
    multi_head_attention_backward,
    multi_head_attention_forward,
    sliding_window_layer_backward,
    sliding_window_layer_forward,
)
from experiments.layer_parameters import (
    Layer,
    get_parameter_gradients,
    get_parameters,
    with_parameters,
)
from experiments.replicates import print_metrics, summarise
from experiments.scaling_analysis import write_csv

KEYS, VALUES, PAIRS = 16, 8, 8
D_MODEL = KEYS + VALUES
HEADS, D_HEAD, WINDOW = 4, 8, 5
BLOCKWISE, BLOCK = "blockwise ", 4  # name prefix and block size, see blockwise_learning.py
TRAIN, VALIDATION = 8192, 2048
STEPS, BATCH, LEARNING_RATE, EVALUATE_EVERY = 3000, 64, 1.0, 100
SEEDS = (0, 1, 2, 3, 4)
MODELS = ("multi-head", "grouped-query", "multi-query", "sliding-window")
RESULTS = Path(__file__).parent / "results"


@dataclass(frozen=True)
class Dataset:
    """Sequences in index form: ``keys`` and ``values`` are ``(B, N)``, ``target`` is ``(B,)``."""

    keys: np.ndarray
    values: np.ndarray
    target: np.ndarray

    @property
    def labels(self) -> np.ndarray:
        """Return the value of the queried pair of every sequence."""
        return np.take_along_axis(self.values, self.target[:, np.newaxis], 1)[:, 0]

    def tokens(self, blind: bool = False) -> np.ndarray:
        """Return the encoded sequences ``(B, N + 1, D_MODEL)``."""
        batch, pairs = self.keys.shape
        x = np.zeros((batch, pairs + 1, D_MODEL))
        rows, columns = np.arange(batch)[:, np.newaxis], np.arange(pairs)
        x[rows, columns, self.keys] = 1.0
        x[rows, columns, KEYS + self.values] = 1.0
        if not blind:
            queried = np.take_along_axis(self.keys, self.target[:, np.newaxis], 1)[:, 0]
            x[np.arange(batch), pairs, queried] = 1.0
        return x

    def take(self, index: np.ndarray) -> Dataset:
        """Return the selected sequences."""
        return Dataset(self.keys[index], self.values[index], self.target[index])


def held_out_value(keys: np.ndarray) -> np.ndarray:
    """Return the value that is never paired with each key during training."""
    return keys % VALUES


def sample(count: int, rng: np.random.Generator, held_out: bool = False) -> Dataset:
    """Draw sequences without held-out combinations, or with one as the target."""
    keys = np.argsort(rng.random((count, KEYS)), axis=1)[:, :PAIRS]
    # An offset in 1..V-1 excludes exactly the held-out value of every key.
    offset = rng.integers(1, VALUES, size=keys.shape)
    target = rng.integers(PAIRS, size=count)
    if held_out:
        offset[np.arange(count), target] = 0
    return Dataset(keys, (held_out_value(keys) + offset) % VALUES, target)


def split(rng: np.random.Generator) -> tuple[Dataset, Dataset]:
    """Return disjoint training and validation sets.

    Two sequences count as equal if they contain the same pairs in any order, because
    the layer cannot distinguish the order.
    """
    data = sample(TRAIN + VALIDATION, rng)
    pairs = np.sort(data.keys * VALUES + data.values, axis=1)
    _, first = np.unique(pairs, axis=0, return_index=True)
    if len(first) != len(pairs):
        raise RuntimeError("duplicate sequences; choose another seed")
    order = np.arange(TRAIN + VALIDATION)
    return data.take(order[:TRAIN]), data.take(order[TRAIN:])


def build_model(name: str, rng: np.random.Generator) -> tuple[Layer, Callable, Callable]:
    """Return ``(layer, forward, backward)``.

    ``"blockwise " + name`` draws the same weights and evaluates the model blockwise.
    """
    if name.startswith(BLOCKWISE):
        inner, _, _ = build_model(name.removeprefix(BLOCKWISE), rng)
        layer = BlockwiseAttention(inner, BLOCK, BLOCK)
        return layer, blockwise_layer_forward, blockwise_layer_backward
    options = {"d_k": D_HEAD, "d_v": D_HEAD, "causal": True, "dtype": np.float64}
    if name in ("grouped-query", "multi-query"):
        groups = 2 if name == "grouped-query" else 1
        layer = GroupedQueryAttention.initialize(D_MODEL, HEADS, groups, rng, **options)
        return layer, grouped_query_attention_forward, grouped_query_attention_backward
    layer = MultiHeadAttention.initialize(D_MODEL, HEADS, rng, **options)
    if name == "multi-head":
        return layer, multi_head_attention_forward, multi_head_attention_backward
    window = SlidingWindowAttention(layer, WINDOW)
    return window, sliding_window_layer_forward, sliding_window_layer_backward


def cross_entropy(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the mean cross-entropy and its gradient with respect to ``logits``."""
    batch = np.arange(len(labels))
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    gradient = np.exp(log_p)
    gradient[batch, labels] -= 1.0
    return float(-log_p[batch, labels].mean()), gradient / len(labels)


def loss_and_gradients(
    layer: Layer, forward: Callable, backward: Callable, x: np.ndarray, labels: np.ndarray
) -> tuple[float, LayerGradients]:
    """Differentiate the mean cross-entropy of a batch."""
    result, context = forward(layer, x)
    loss, grad_logits = cross_entropy(result.output[:, -1, KEYS:], labels)
    upstream = np.zeros_like(result.output)
    upstream[:, -1, KEYS:] = grad_logits
    return loss, backward(context, upstream)


def evaluate(layer: Layer, x: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return ``(loss, accuracy)``."""
    logits = layer(x).output[:, -1, KEYS:]
    loss, _ = cross_entropy(logits, labels)
    return loss, float((logits.argmax(axis=1) == labels).mean())


def baseline_accuracies(data: Dataset) -> dict[str, float]:
    """Return the accuracies of predictors that ignore the query."""
    labels = data.labels
    counts = np.sum(data.values[:, :, np.newaxis] == np.arange(VALUES), axis=1)
    # Among equally frequent values a random choice is right with probability 1/ties.
    most = counts == counts.max(axis=1, keepdims=True)
    hit = most[np.arange(len(labels)), labels] / most.sum(axis=1)
    return {
        "constant_accuracy": float(np.bincount(labels, minlength=VALUES).max() / len(labels)),
        "bag_of_values_accuracy": float(hit.mean()),
    }


def query_attention(layer: Layer, data: Dataset) -> dict[str, float]:
    """Return where the query token attends, for layers with dense weights.

    In every sequence the head with the largest weight on the target pair is selected.
    ``target_attention`` is the mean of this weight, ``self_attention`` that of the weight the
    same head puts on the query token itself.
    """
    weights = layer(data.tokens()).weights[:, :, -1]  # (B, h, N + 1)
    rows = np.arange(len(data.target))
    head = weights[rows, :, data.target].argmax(axis=1)
    return {
        "target_attention": float(weights[rows, head, data.target].mean()),
        "self_attention": float(weights[rows, head, -1].mean()),
    }


def train(
    name: str,
    seed: int,
    *,
    blind: bool = False,
    steps: int = STEPS,
    observe: Callable[[int, Layer, np.ndarray, np.ndarray], None] | None = None,
) -> tuple[list[dict], dict[str, float]]:
    """Train one model and return ``(learning curve, final metrics)``.

    ``observe(step, layer, x, labels)`` is called with the batch of every step, before the update.
    """
    streams = np.random.SeedSequence([seed, 7]).spawn(4)
    data_rng, layer_rng, batch_rng, test_rng = map(np.random.default_rng, streams)
    training, validation = split(data_rng)
    held_out = sample(VALIDATION, test_rng, held_out=True)
    layer, forward, backward = build_model(name, layer_rng)
    sets = {
        "train": training.take(np.arange(VALIDATION)),
        "validation": validation,
        "held_out": held_out,
    }
    encoded = {n: (d.tokens(blind), d.labels) for n, d in sets.items()}
    curve = []

    def record(step: int) -> dict[str, float]:
        row: dict[str, float] = {"step": step}
        for n, (x, labels) in encoded.items():
            row[f"{n}_loss"], row[f"{n}_accuracy"] = evaluate(layer, x, labels)
        curve.append(row)
        return row

    untrained = record(0)
    order = np.empty(0, dtype=np.int64)
    for step in range(1, steps + 1):
        if len(order) < BATCH:
            order = batch_rng.permutation(TRAIN)
        batch, order = training.take(order[:BATCH]), order[BATCH:]
        x, labels = batch.tokens(blind), batch.labels
        if observe is not None:
            observe(step, layer, x, labels)
        _, gradients = loss_and_gradients(layer, forward, backward, x, labels)
        updates = get_parameter_gradients(gradients)
        layer = with_parameters(
            layer,
            {n: w - LEARNING_RATE * updates[n] for n, w in get_parameters(layer).items()},
        )
        if step % EVALUATE_EVERY == 0 or step == steps:
            final = record(step)

    metrics = {
        "parameters": float(sum(w.size for w in get_parameters(layer).values())),
        "untrained_loss": untrained["validation_loss"],
        "untrained_accuracy": untrained["validation_accuracy"],
        **{k: v for k, v in final.items() if k != "step"},
        **baseline_accuracies(validation),
    }
    if not blind:
        shift = test_rng.integers(1, PAIRS, size=VALIDATION)
        moved = Dataset(
            validation.keys, validation.values, (validation.target + shift) % PAIRS
        )
        x = moved.tokens()
        metrics["redirected_new_accuracy"] = evaluate(layer, x, moved.labels)[1]
        metrics["redirected_old_accuracy"] = evaluate(layer, x, validation.labels)[1]
        if name != "sliding-window" and not name.startswith(BLOCKWISE):
            metrics |= query_attention(layer, validation)
    return curve, metrics


def run_experiment(
    seeds: tuple[int, ...] = SEEDS, steps: int = STEPS
) -> tuple[list[dict], list[dict]]:
    """Return ``(learning curves, summary rows)`` of all models and the blind control."""
    configurations = [(m, False) for m in MODELS] + [("multi-head", True)]
    # The runs are independent and seeded, so the number of processes changes no result.
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        futures = {
            (name, blind, seed): pool.submit(train, name, seed, blind=blind, steps=steps)
            for name, blind in configurations
            for seed in seeds
        }
        results = {key: future.result() for key, future in futures.items()}
    curves, summary = [], []
    for name, blind in configurations:
        label = f"{name} (blind)" if blind else name
        for seed in seeds:
            curve, _ = results[name, blind, seed]
            curves += [{"model": label, "seed": seed, **row} for row in curve]
        summary += summarise({"model": label}, [results[name, blind, s][1] for s in seeds])
    return curves, summary


def main() -> None:
    """Run the experiment and store the results."""
    curves, summary = run_experiment()
    write_csv(RESULTS / "learning_curves.csv", curves)
    write_csv(RESULTS / "learning_summary.csv", summary)
    print_metrics(summary, "model")


if __name__ == "__main__":
    main()
