# Pretrained Models: Reconstruction, Gradients and Decoding

The attention layers of three small language models are evaluated with the NumPy code of this repository and compared with the reference
implementation, the Transformers library. Attention patterns and head removal are the subject of [head_specialization.md](head_specialization.md).

## Models

| | GPT-2 Small | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|---|
| Repository | `openai-community/gpt2` | `HuggingFaceTB/SmolLM2-135M` | `Qwen/Qwen2.5-0.5B` |
| Revision | `607a30d` | `93efa2f` | `060db64` |
| Licence | MIT | Apache-2.0 | Apache-2.0 |
| Parameters | 124,439,808 | 134,515,008 | 494,032,768 |
| Layers, $d$ | 12, 768 | 30, 576 | 24, 896 |
| Query heads, key/value heads | 12, 12 (multi-head) | 9, 3 (grouped) | 14, 2 (grouped) |
| $d_k = d_v$ | 64 | 64 | 64 |
| Positions | learned, added to the input | rotary, $\theta = 10^5$ | rotary, $\theta = 10^6$ |
| Biases | $Q, K, V, O$ | none | $Q, K, V$ |

Full revisions and the software versions are in `pretrained_models.csv` and `pretrained_environment.csv` (all CSV files are in
`experiments/results/`): AMD Ryzen 9 7900, Python 3.12.10, NumPy 2.5.4, PyTorch 2.16.0 (CPU), Transformers 5.27.1, Tokenizers 0.23.3.

The models differ in tokenizer, size, training data and training procedure. **Differences between them are not effects of the attention
architecture.** The weights are not part of this repository.

## Adapters

`adapt_attention(model, layer)` copies the weights of one layer into the ordinary layers of this package. What had to be respected:

| Property | Treatment |
|---|---|
| GPT-2 stores one $(d, 3d)$ matrix for $Q, K, V$ | split by columns; it is a `Conv1D`, whose weight already has the layout $(d_{in}, d_{out})$ |
| `nn.Linear` stores $(d_{out}, d_{in})$ | transposed |
| Head order | query head $i$ uses key/value head $\lfloor i g / h \rfloor$, as in this package |
| Rotary encoding | applied to $Q$ and $K$ after the projection, component $i$ paired with $i + d_k/2$ |
| Learned positions | already part of the layer input, nothing to do |
| Score scale | $1/\sqrt{d_k}$ in all three; other scales are rejected |
| Mask | causal and key padding, reproduced from the boolean masks of this package |

Rejected with an error: scaled rotary variants, sliding windows, cross-attention, scaling by the layer index and all other model types.

`record_attention` records the tensors of the reference during a forward pass of the whole model, in evaluation mode and with the `eager`
attention function. Every layer therefore sees its real input, and only tensors of the same stage are compared.

## Forward reconstruction

`experiments/pretrained_reconstruction.py`; all layers at 128 tokens, and the first, middle and last layer at 8, 32, 512 and 128 tokens with
padding. Two natural texts and one random sequence each. Two statements have to be separated:

* **Attention core**: encoded $Q$ and $K$, and $V$, are taken from the reference. Only the attention function is tested.
* **Layer**: the input of the module is taken from the reference. Projections and position encoding are tested as well.

Relative error $\lVert a - r \rVert / \lVert r \rVert$ in float32, maximum (median) over all layers and configurations:

| Quantity | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Core, weights, dense | 1.7e-7 (1.2e-7) | 3.7e-7 (1.1e-7) | 1.2e-5 (1.1e-7) |
| Core, head outputs, dense | 2.9e-7 (1.1e-7) | 3.8e-7 (1.1e-7) | 8.3e-6 (1.1e-7) |
| Core, head outputs, blockwise | 2.9e-7 (1.9e-7) | 3.8e-7 (2.4e-7) | 8.3e-6 (2.9e-7) |
| Layer, $Q$ | 3.3e-7 (3.1e-7) | 2.6e-7 (2.4e-7) | 2.5e-7 (1.6e-7) |
| Layer, $K$ | 3.6e-7 (3.4e-7) | 4.6e-7 (2.5e-7) | 3.9e-7 (2.4e-7) |
| Layer, $V$ | 3.6e-7 (3.4e-7) | 4.7e-7 (3.2e-7) | 6.9e-7 (3.9e-7) |
| Layer, scores | 4.6e-7 (3.0e-7) | 6.0e-7 (3.8e-7) | 8.1e-7 (2.7e-7) |
| Layer, weights | 2.0e-6 (5.9e-7) | 8.9e-7 (5.5e-7) | 1.3e-5 (8.7e-7) |
| Layer, head outputs | 1.6e-6 (9.0e-7) | 1.1e-6 (8.0e-7) | 8.3e-6 (1.0e-6) |
| Layer, output, dense | 2.6e-6 (1.1e-6) | 1.2e-6 (8.5e-7) | 4.6e-6 (1.2e-6) |
| Layer, output, cached | 2.6e-6 (1.1e-6) | 1.3e-6 (8.8e-7) | 4.3e-6 (1.1e-6) |
| Layer, output, cached and blockwise | 2.6e-6 (1.1e-6) | 1.3e-6 (9.0e-7) | 7.0e-6 (1.2e-6) |

Maximum, mean and root mean square errors and cosine similarities are in `pretrained_reconstruction.csv`. $1 - \cos$ is at most 8.0e-11.

* **The larger errors of Qwen2.5 are explained by its scores.** They reach 1,728 in magnitude, against 134 in GPT-2 and 46 in SmolLM2. A score is a
  sum of 64 products and has an absolute error of about $\varepsilon \kappa$ with $\kappa = \max_s \sum_i |q_i k_{si}| / \sqrt{d_k}$; the softmax turns it into a
  relative error of the weights. Relative to the resulting first-order bound $2 \varepsilon (1 + \kappa) (P |V|)$, the largest error of the
  head outputs is 1.36 for GPT-2, 0.95 for SmolLM2 and 1.08 for Qwen2.5. The bound ignores the dimension $d_k$, so a ratio
  slightly above one is no contradiction.
* **float64.** For GPT-2 the core agrees to 5.0e-16 and the layer output to 7.2e-15. For the other two models, the reference evaluates the rotary
  angles and the softmax in float32 even if the model is float64. Their projections agree to 1.0e-15, but the encoded queries only to 2.1e-8 and
  the weights to 1.5e-7 and 2.7e-6. This limit is set by the reference, not by the layer under test.
* **Rotary encoding in float32.** The cosines and sines differ from float64 by up to 6.9e-6 at positions 0 to 127, and by up to 4.6e-4 at positions 8000 to 8127, because
  the rounding error of the angle grows with the position (`pretrained_position_encoding.csv`). This package uses float32 angles as well, in order to reproduce the reference.

## Gradients

### Validation

`experiments/pretrained_gradient_analysis.py` compares the manual backward pass with PyTorch autograd for all 66 layers. The gradients come either
from the language-model loss, back-propagated through the whole model, or from a normally distributed synthetic gradient of the head outputs.
Normalised error $\lVert a - r \rVert / (\lVert a \rVert + \lVert r \rVert)$, maximum (median):

| Dtype | Scope | Upstream | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|---|---|
| float32 | core: $\bar Q, \bar K, \bar V$ | loss | 7.0e-7 (1.3e-7) | 7.1e-7 (2.0e-7) | 4.2e-6 (2.4e-7) |
| float32 | core | synthetic | 6.7e-7 (1.4e-7) | 5.0e-7 (1.9e-7) | 5.7e-6 (2.2e-7) |
| float32 | layer: input, weights, biases | loss | 1.2e-6 (3.3e-7) | 8.0e-7 (4.2e-7) | 5.3e-6 (5.8e-7) |
| float64 | core | loss | 7.1e-16 (2.2e-16) | 2.7e-7 (7.8e-8) | 3.2e-6 (1.0e-7) |
| float64 | layer | loss | 3.8e-15 (1.0e-15) | 2.1e-7 (6.4e-8) | 4.2e-6 (1.0e-7) |

The float64 rows of SmolLM2 and Qwen2.5 are again limited by the float32 softmax of the reference. The core rows contain the dense and the blockwise
backward pass. The gradient of the key bias in GPT-2 is exactly zero in theory: a constant added to all keys shifts all scores of a query alike.
Both implementations return rounding errors, which are therefore measured relative to the gradient of the query bias.

### Dynamics

Three conditions with the same real activations as input, 8 natural texts of 128 tokens:

* **trained, loss**: trained weights and the gradient of the language-model loss;
* **trained, synthetic**: trained weights and a normal upstream gradient of the same norm;
* **shuffled, synthetic**: the same upstream gradient, with the entries of every weight matrix permuted at random.

Median over the layers of the mean over the texts (`pretrained_gradient_statistics.csv`):

| Statistic | Model | Trained, loss | Trained, synthetic | Shuffled, synthetic |
|---|---|---|---|---|
| Share of $\lVert \bar V \rVert^2$ at the first token | GPT-2 | 0.93 | 0.90 | 0.25 |
| | SmolLM2 | 0.76 | 0.70 | 0.19 |
| | Qwen2.5 | 0.76 | 0.65 | 0.17 |
| Effective share of positions, $\bar V$ | GPT-2 | 0.013 | 0.016 | 0.066 |
| | SmolLM2 | 0.016 | 0.020 | 0.115 |
| | Qwen2.5 | 0.017 | 0.020 | 0.121 |
| Effective share of heads, $\bar Q$ | GPT-2 | 0.55 | 0.68 | 0.95 |
| | SmolLM2 | 0.64 | 0.75 | 0.96 |
| | Qwen2.5 | 0.57 | 0.74 | 0.90 |
| Cosine similarity of the weights of two heads | GPT-2 | 0.77 | 0.77 | 0.52 |
| | SmolLM2 | 0.75 | 0.75 | 0.42 |
| | Qwen2.5 | 0.65 | 0.65 | 0.27 |
| Mean \|cosine\| of the score gradients of two heads | GPT-2 | 0.09 | 0.08 | 0.04 |
| | SmolLM2 | 0.10 | 0.07 | 0.03 |
| | Qwen2.5 | 0.11 | 0.08 | 0.02 |

* **The gradient of the values concentrates on the first token.** This recurs in all three models and is much stronger than the concentration that a causal mask alone
  causes in random layers ([gradient_dynamics.md](gradient_dynamics.md)). The effect is already present with a synthetic upstream gradient, so it follows mostly from the
  attention weights: $\bar V = P^\top G$, and many heads put most of their weight on the first token ([head_specialization.md](head_specialization.md)). In the
  first third of the layers of SmolLM2, where this attention is weak, the share is only 0.35.
* **Similar attention does not mean similar gradients.** The heads of trained layers attend *more* alike than those of shuffled layers, but their score gradients are nearly
  orthogonal, as for random layers. The correlation between both similarities over pairs of heads is weak: median 0.25, 0.22 and 0.19 under the loss.
* **Gradients are distributed less evenly over the heads** than in shuffled layers, and less evenly under the loss than under a synthetic gradient.
* Across the layers, the norm of the gradient at the layer output falls towards the output of the network, by a factor of 2.6 to 4.1 between the medians of the first and the last third.
  Magnitudes of different models are not comparable, because their activations have different scales.

**Shared key/value heads.** For $r$ query heads with uncorrelated contributions, the norm of the summed gradient is $\sqrt r$ times that of one contribution; for equal contributions it is $r$ times. Median and range over the layers:

| Model, $r$ | $\sqrt r$ | $\bar K$, loss | $\bar K$, shuffled | $\bar V$, loss | $\bar V$, shuffled |
|---|---|---|---|---|---|
| SmolLM2, 3 | 1.73 | 1.57 [1.42, 1.86] | 1.73 [1.72, 1.74] | 1.40 [0.73, 2.04] | 1.73 [1.71, 1.74] |
| Qwen2.5, 7 | 2.65 | 2.38 [1.98, 2.96] | 2.65 [2.62, 2.66] | 2.19 [1.40, 3.48] | 2.65 [2.61, 2.67] |

The contributions in these two trained models are weakly *anti*-correlated in the median layer. The accumulated gradient is at or slightly below the value for independent
heads and far from $r$. Two models with 8 texts do not establish this as a property of grouped-query attention.

## Cached decoding with real weights

`experiments/pretrained_decoding_validation.py`. Every layer processes the real hidden states of 96 tokens of two texts. Relative error of the layer output against the single pass of the reference, maximum (median) over the layers:

| Evaluation | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Reference with its own cache, as a scale | 2.2e-6 (1.2e-6) | 1.1e-6 (7.2e-7) | 1.7e-6 (1.1e-6) |
| Full causal | 2.3e-6 (1.2e-6) | 1.1e-6 (9.2e-7) | 2.2e-6 (1.3e-6) |
| Token by token | 2.2e-6 (1.1e-6) | 1.2e-6 (9.1e-7) | 3.2e-6 (1.1e-6) |
| Prompt of 64, then single tokens | 2.2e-6 (1.2e-6) | 1.1e-6 (9.2e-7) | 2.5e-6 (1.2e-6) |
| Chunks of 10 | 2.3e-6 (1.2e-6) | 1.2e-6 (9.3e-7) | 2.4e-6 (1.3e-6) |
| Blockwise, prompt then single tokens | 2.2e-6 (1.2e-6) | 1.2e-6 (9.2e-7) | 2.8e-6 (1.2e-6) |
| Blockwise, chunks of 10 | 2.3e-6 (1.2e-6) | 1.2e-6 (9.3e-7) | 3.2e-6 (1.3e-6) |
| Cached keys | 6.7e-7 (4.9e-7) | 6.0e-7 (3.5e-7) | 6.4e-7 (4.4e-7) |
| Cached values | 8.9e-7 (7.8e-7) | 9.1e-7 (6.7e-7) | 1.8e-6 (1.0e-6) |
| *Control*: positions restarted at 0 | – | 0.67 (0.49) | 0.72 (0.50) |

* All evaluations are as close to the reference as the reference with a cache is to itself.
* The cache contents equal those of the reference. Both store keys *after* the rotary encoding, which is possible because it depends on the absolute position of the key only.
* The control shows that the test detects lost positions: if the second part of the sequence is encoded as if it started at position 0, the error is of order one. GPT-2 adds positions outside the attention layer and has no such control.

**Whole model.** All attention modules of the reference were replaced by the cached layers of this package, and 40 tokens were generated greedily from three prompts of 64 tokens. All 40 tokens
agree for the three models, for dense and for blockwise evaluation. The largest difference of a logit is 1.2e-3 for GPT-2, 5.0e-5 for SmolLM2 and 5.4e-5 for Qwen2.5. The smallest margin between the
two best tokens was 0.0022, larger than the logit difference in the same run (`pretrained_generation.csv`). Embeddings, normalisation and feed-forward layers remained PyTorch. This is a test of correctness, **not** a measurement of generation speed.

### Cache memory

Bytes of all layers in float32 for one sequence, from allocated caches; for 96 tokens the size was also compared with the cache of the reference, which is identical (`pretrained_cache_memory.csv`).

| Model | $h$, $g$ | 1024 tokens | 4096 tokens | With $g = h$, 4096 tokens | Per token |
|---|---|---|---|---|---|
| GPT-2 | 12, 12 | 72 MiB | not possible, 1024 positions | – | 72 KiB |
| SmolLM2 | 9, 3 | 45 MiB | 180 MiB | 540 MiB | 45 KiB |
| Qwen2.5 | 14, 2 | 24 MiB | 96 MiB | 672 MiB | 24 KiB |

The column $g = h$ is arithmetic for a hypothetical layout, not a measured model. Qwen2.5 has four times the parameters of GPT-2 and a third of its cache.

### Layer latency

Median time of one single-token step, and of evaluating the layer again for all tokens, in milliseconds (`pretrained_layer_latency.csv`; middle layer, batch size one, one BLAS thread, 30 repeats):

| Context | | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|---|
| 128 | whole layer | 5.47 | 2.54 | 4.71 |
| 128 | cached | 0.217 | 0.181 | 0.246 |
| 128 | cached, blockwise | 0.325 | 0.287 | 0.353 |
| 512 | whole layer | 30.9 | 17.3 | 29.8 |
| 512 | cached | 0.632 | 0.431 | 0.584 |
| 512 | cached, blockwise | 0.974 | 0.743 | 0.814 |
| 1000 | whole layer | 93.8 | 58.4 | 99 |
| 1000 | cached | 0.728 | 0.596 | 0.67 |
| 1000 | cached, blockwise | 1.61 | 1.35 | 1.33 |

The cached step is 98 to 148 times faster than the whole layer at 1000 tokens. These are times of *one attention layer in NumPy*. A model has 12 to 30 of them, as well as feed-forward, normalisation and output layers, which were not timed. The table is no basis for a comparison of the models as language models.

## Limitations

* Three small models, one revision each, English text and Python code written for this project, at most 512 tokens for the reconstruction and 128 for statistics.
* Eight texts per category. Standard deviations describe the scatter between these texts, not a population of texts.
* The reference is one library version on one CPU. Agreement shows that both implementations compute the same function; an error common to both would not be detected. That the models work as intended is only supported by sensible predictions.
* Gradients are those of trained models at fixed weights, not gradients during training.

## Reproduction

```
python -m pip install -e ".[pretrained]"
python -m experiments.pretrained_common --download   # 1.8 GB into the cache of the Hugging Face Hub
python -m experiments.pretrained_common              # models and environment
python -m experiments.pretrained_reconstruction
python -m experiments.pretrained_gradient_analysis
python -m experiments.pretrained_decoding_validation
python -m experiments.pretrained_decoding_validation --latency   # needs an idle machine
python -m pytest -m pretrained
```

Each experiment takes one to three minutes for all three models in parallel; `--models gpt2` runs one of them. The recorded runs used a machine with 48 GB of memory.
