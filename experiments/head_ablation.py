r"""Removal of attention heads in pretrained models.

The outputs of the removed heads are set to zero before the output projection of their layer. No
other activation of that layer changes, and nothing is retrained. Later layers see the changed
hidden states. Removing a head therefore measures the effect of this intervention, not what the
head is for.

Two experiments
---------------
single   every head is removed on its own (``head_ablation_single.csv``)
group    a third of the heads of one layer is removed (``head_ablation_groups.csv``), chosen by

         high_entropy, low_entropy         normalised entropy of the attention weights
         high_similarity, low_similarity   mean cosine similarity of the weights to the other heads
         random                            five random draws

The scores for the selection come from other texts than the evaluation: four natural and four code
samples each. Every strategy removes the same number of heads.

Effects, per text of 128 tokens
-------------------------------
layer_change    ``|Y' - Y| / |Y|`` of the output of the layer
hidden_change   the same for the hidden states after the last layer
logit_change    root mean square difference of the logits after removing their mean per position,
                which the prediction ignores
divergence      ``KL(p || p')`` in nats of the next-token distribution, mean over the positions
loss_change     change of the mean next-token cross-entropy in nats

``head_ablation_correlation.csv`` holds rank correlations (Spearman) over the heads between
statistics of the attention weights and the effect of removing the head: over all heads of a model,
and as mean over its layers of the correlation within a layer. The former is dominated by
differences between layers.

Run ``python -m experiments.head_ablation`` from the repository root.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from attention.analysis import (
    attention_on_targets,
    first_token_targets,
    head_redundancy,
    normalized_head_entropy,
    prediction_divergence,
    select_heads,
    token_losses,
)
from attention.analysis.pretrained import attention_modules, heads_removed, record_attention
from attention.masking import causal_mask
from experiments.pretrained_attention_analysis import rank_correlation
from experiments.pretrained_common import (
    SEED,
    open_model,
    rounded,
    run_models,
    save,
    stage,
    summary_statistics,
)
from experiments.prompts import build_tokens

LENGTH = 128
SELECTION, EVALUATION = range(4), range(4, 8)
RANDOM_DRAWS = 5
STRATEGIES = {
    "high_entropy": ("entropy", True),
    "low_entropy": ("entropy", False),
    "high_similarity": ("similarity", True),
    "low_similarity": ("similarity", False),
}
EFFECTS = ("layer_change", "hidden_change", "logit_change", "divergence", "loss_change")
STATISTICS = ("entropy", "similarity", "first", "output_norm")


def texts(tokenizer, samples: range) -> np.ndarray:
    return np.concatenate(
        [
            build_tokens(tokenizer, category, LENGTH, samples)
            for category in ("natural_language", "source_code")
        ]
    )


def head_scores(model, tokens: np.ndarray) -> dict[str, np.ndarray]:
    """Return statistics ``(layers, h)`` of the heads, averaged over the selection texts."""
    import torch

    with torch.no_grad(), record_attention(model) as traces:
        model(torch.from_numpy(tokens), use_cache=False)
    scores: dict[str, list] = {name: [] for name in STATISTICS}
    for index in sorted(traces):
        weights = traces[index].weights.numpy()
        entropy = normalized_head_entropy(weights, mask=causal_mask(LENGTH))
        first = attention_on_targets(weights, first_token_targets(LENGTH))
        # Contribution H_i W_O^(i) to the output of the layer.
        module = attention_modules(model)[index]
        heads = traces[index].heads  # (B, T, h, d_v)
        if hasattr(module, "c_proj"):
            output = module.c_proj.weight
        else:
            output = module.o_proj.weight.T
        blocks = output.unflatten(0, (heads.shape[2], -1))
        contribution = torch.einsum("bthd,hdo->btho", heads, blocks)
        norms = contribution.square().sum(dim=(1, 3)).sqrt().numpy()
        scores["entropy"].append(entropy.mean(axis=0))
        scores["similarity"].append(head_redundancy(weights).mean_similarity.mean(axis=0))
        scores["first"].append(first.mean(axis=0))
        scores["output_norm"].append(norms.mean(axis=0))
    return {name: np.stack(values) for name, values in scores.items()}


class Evaluation:
    """The unchanged model on the evaluation texts, and the effect of a removal.

    The hidden states before the changed layer do not depend on the removal, so they are computed
    once and only the remaining layers are evaluated again.
    """

    def __init__(self, model, tokens: np.ndarray) -> None:
        import torch

        self.model, self.tokens = model, tokens
        self.ids = torch.from_numpy(tokens)
        with torch.inference_mode(), record_attention(model) as traces:
            result = model(self.ids, use_cache=False, output_hidden_states=True)
        self.states, self.logits = result.hidden_states, result.logits
        self.outputs = {i: trace.output for i, trace in traces.items()}
        self.losses = self._losses(self.logits)
        self.log_probabilities = torch.log_softmax(self.logits, dim=-1)
        self.probabilities = self.log_probabilities.exp()

    def run(self, layer: int, heads: np.ndarray):
        """Return last hidden states, logits and the output of ``layer`` without ``heads``."""
        import torch

        with (
            torch.inference_mode(),
            record_attention(self.model, [layer]) as traces,
            heads_removed(self.model, {layer: heads}),
            only_layers_from(self.model, layer),
        ):
            result = self.model(
                inputs_embeds=self.states[layer], use_cache=False, output_hidden_states=True
            )
        return result.hidden_states[-1], result.logits, traces[layer].output

    def _losses(self, logits):
        import torch

        predicted = logits[:, :-1].flatten(0, 1)
        losses = torch.nn.functional.cross_entropy(
            predicted, self.ids[:, 1:].flatten(), reduction="none"
        )
        return losses.view(len(self.ids), -1).mean(dim=-1).numpy()

    def effect(self, layer: int, heads: np.ndarray) -> dict[str, np.ndarray]:
        """Return the effects of the module documentation, one value per text."""
        import torch

        hidden, logits, output = self.run(layer, heads)

        def relative(changed, reference):
            axes = (1, 2)
            return ((changed - reference).norm(dim=axes) / reference.norm(dim=axes)).numpy()

        difference = logits - self.logits
        difference = difference - difference.mean(dim=-1, keepdim=True)
        ratio = self.log_probabilities - torch.log_softmax(logits, dim=-1)
        return {
            "layer_change": relative(output, self.outputs[layer]),
            "hidden_change": relative(hidden, self.states[-1]),
            "logit_change": difference.square().mean(dim=(1, 2)).sqrt().numpy(),
            "divergence": (self.probabilities * ratio).sum(dim=-1).mean(dim=-1).numpy(),
            "loss_change": self._losses(logits) - self.losses,
        }


@contextmanager
def only_layers_from(model, first: int):
    """Evaluate ``model`` from layer ``first`` on; ``inputs_embeds`` is then its hidden state."""
    if hasattr(model, "transformer"):
        trunk, name = model.transformer, "h"
    else:
        trunk, name = model.model, "layers"
    layers = getattr(trunk, name)
    handles = []
    if hasattr(trunk, "wpe"):  # the hidden state already contains the learned positions
        handles.append(trunk.wpe.register_forward_hook(lambda _m, _i, output: 0 * output))
    setattr(trunk, name, layers[first:])
    try:
        yield
    finally:
        setattr(trunk, name, layers)
        for handle in handles:
            handle.remove()


def check_measures(evaluation: Evaluation, layer: int) -> None:
    """Verify one removal by a complete evaluation and the float64 functions of the package."""
    import torch

    heads = np.array([0])
    effect = evaluation.effect(layer, heads)
    with torch.inference_mode(), heads_removed(evaluation.model, {layer: heads}):
        logits = evaluation.model(evaluation.ids, use_cache=False).logits
    reference = evaluation.logits.numpy()
    divergence = prediction_divergence(logits.numpy(), reference).mean(axis=-1)
    change = token_losses(logits.numpy(), evaluation.tokens).mean(axis=-1)
    change -= token_losses(reference, evaluation.tokens).mean(axis=-1)
    np.testing.assert_allclose(effect["divergence"], divergence, rtol=1e-2, atol=1e-5)
    np.testing.assert_allclose(effect["loss_change"], change, atol=1e-5)


def correlation_rows(name: str, scores: dict, effects: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for statistic, x in scores.items():
        for effect in ("layer_change", "divergence", "loss_change"):
            y = effects[effect]
            within = np.array([rank_correlation(a, b) for a, b in zip(x, y)])
            rows.append(
                {
                    "model": name,
                    "statistic": statistic,
                    "effect": effect,
                    "over_all_heads": rounded(rank_correlation(x.ravel(), y.ravel())),
                    "within_layer_mean": rounded(within.mean()),
                    "within_layer_std": rounded(within.std(ddof=1)),
                    "heads": x.size,
                    "layers": len(x),
                }
            )
    x, y = effects["layer_change"], effects["divergence"]
    rows.append(
        rows[-1]
        | {
            "statistic": "layer_change",
            "effect": "divergence",
            "over_all_heads": rounded(rank_correlation(x.ravel(), y.ravel())),
            "within_layer_mean": rounded(np.mean([rank_correlation(a, b) for a, b in zip(x, y)])),
            "within_layer_std": "",
        }
    )
    return rows


def run_model(name: str) -> dict[str, list[dict]]:
    model, tokenizer = open_model(name)
    scores = head_scores(model, texts(tokenizer, SELECTION))
    evaluation = Evaluation(model, texts(tokenizer, EVALUATION))
    layers, heads = scores["entropy"].shape
    check_measures(evaluation, layers // 2)
    rng = np.random.default_rng(SEED)

    single, effects = [], {effect: np.empty((layers, heads)) for effect in EFFECTS}
    for layer in range(layers):
        for head in range(heads):
            effect = evaluation.effect(layer, np.array([head]))
            for key, values in effect.items():
                effects[key][layer, head] = values.mean()
            single.append(
                {
                    "model": name,
                    "layer": layer,
                    "stage": stage(layer, layers),
                    "head": head,
                    **{key: rounded(x[layer, head]) for key, x in scores.items()},
                    **{key: rounded(values.mean()) for key, values in effect.items()},
                    "loss_change_std": rounded(effect["loss_change"].std(ddof=1)),
                }
            )

    groups, count = [], max(1, heads // 3)
    for layer in range(layers):
        selections = [
            (strategy, 0, select_heads(scores[score][layer], count, highest=highest))
            for strategy, (score, highest) in STRATEGIES.items()
        ]
        selections += [
            ("random", draw, np.sort(rng.choice(heads, count, replace=False)))
            for draw in range(RANDOM_DRAWS)
        ]
        for strategy, draw, removed in selections:
            effect = evaluation.effect(layer, removed)
            groups.append(
                {
                    "model": name,
                    "layer": layer,
                    "stage": stage(layer, layers),
                    "strategy": strategy,
                    "draw": draw,
                    "removed": " ".join(map(str, removed)),
                    **{
                        key: value
                        for effect_name, values in effect.items()
                        for key, value in summary_statistics(values, f"{effect_name}_").items()
                    },
                    "texts": len(evaluation.tokens),
                }
            )
    return {
        "single": single,
        "groups": groups,
        "correlation": correlation_rows(name, scores, effects),
    }


def main() -> None:
    parts = run_models(run_model, __doc__)
    rows = {
        file: save(f"head_ablation_{file}.csv", (part[file] for part in parts)) for file in parts[0]
    }
    for name in dict.fromkeys(row["model"] for row in rows["groups"]):
        for strategy in (*STRATEGIES, "random"):
            found = [r for r in rows["groups"] if (r["model"], r["strategy"]) == (name, strategy)]
            print(f"{name:<14}{strategy:<16}", end="")
            for effect in EFFECTS:
                values = [row[f"{effect}_mean"] for row in found]
                print(f" {effect} {np.mean(values):.3g} (median {np.median(values):.3g})", end="")
            print()
    for row in rows["correlation"]:
        print(*row.values())


if __name__ == "__main__":
    main()
