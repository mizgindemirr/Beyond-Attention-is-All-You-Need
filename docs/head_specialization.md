# Attention Heads of Pretrained Models: Patterns and Removal

Statistics of the attention weights of GPT-2 Small, SmolLM2-135M and Qwen2.5-0.5B, and the effect of removing heads. Models, revisions and the validation of the recorded tensors are described in
[pretrained_model_analysis.md](pretrained_model_analysis.md), the statistics in [head_analysis.md](head_analysis.md). Scripts: `experiments/pretrained_attention_analysis.py` and `experiments/head_ablation.py`.

**What this can show.** A pattern describes where a head puts its weight. It does not show what information is moved, whether the head is "for" a task, or whether the output depends on it (Jain and Wallace, 2019). Removal tests the last point, for the given texts and without
retraining. Names such as *previous-token head* below are descriptions of a pattern.

## Inputs

Eight samples of 128 tokens in each of eight categories (`experiments/prompts.py`, texts written for this project):

| Category | Content |
|---|---|
| Natural language, source code, structured text | English prose, Python functions, records |
| Repeated token | one word, 128 times |
| Repeated phrase | 16 random tokens, eight times |
| Random tokens | drawn uniformly from ids 1000 to 39,999 |
| Long range | a fact, about 100 tokens of prose, then a question about the fact |
| Key-value | a list of pairs, then a key |

The unit of replication is the sample. **Tokenizers matter**: the same text is divided differently by the three models, "first token" is an ordinary word piece because none of the tokenizers adds a start token here, and random ids are different strings for each model.

## Layers

Natural language, mean over the layers of the first, middle and last third (`pretrained_layers.csv`; standard deviations between texts are listed there):

| Metric | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Entropy, nats | 2.29, 1.50, 1.78 | 2.13, 1.75, 1.43 | 1.97, 1.77, 1.79 |
| Entropy / ln(admissible keys) | 0.59, 0.38, 0.45 | 0.54, 0.45, 0.37 | 0.51, 0.46, 0.45 |
| Largest weight of a query | 0.38, 0.62, 0.59 | 0.38, 0.52, 0.64 | 0.47, 0.53, 0.55 |
| Weight on the first token (uniform: 0.035) | 0.18, 0.57, 0.57 | 0.11, 0.40, 0.59 | 0.29, 0.42, 0.44 |
| Weight on the 8 most recent tokens (uniform: 0.18) | 0.53, 0.29, 0.17 | 0.29, 0.38, 0.23 | 0.40, 0.35, 0.24 |
| Weight on the previous token (uniform: 0.035) | 0.14, 0.10, 0.05 | 0.08, 0.12, 0.06 | 0.12, 0.09, 0.06 |
| Mean distance, tokens | 20, 39, 44 | 32, 32, 43 | 28, 33, 40 |
| Effective rank / T | 0.50, 0.26, 0.18 | 0.30, 0.36, 0.24 | 0.41, 0.34, 0.24 |
| Share of the leading singular value, squared | 0.43, 0.84, 0.89 | 0.57, 0.68, 0.83 | 0.54, 0.67, 0.73 |
| Cosine similarity of two heads | 0.57, 0.77, 0.81 | 0.76, 0.71, 0.78 | 0.58, 0.64, 0.77 |
| Jensen-Shannon divergence of two heads, nats | 0.24, 0.19, 0.15 | 0.16, 0.19, 0.16 | 0.26, 0.24, 0.17 |

* **The first token collects much of the weight**, 44, 37 and 39 % on average over all heads against 3.5 % for uniform attention. This is the attention sink described by Xiao et al. (2024). In all three models it is weakest in the first third of the layers.
* **It drives several other metrics.** A head that always attends to one token has low entropy, low rank, a large distance and a high similarity to other such heads. High similarity in late layers is therefore largely this shared column, and not evidence of equal computations.
* These are averages. Neighbouring layers differ strongly, and the trends over depth are not monotonic.
* Trained heads are more similar to each other than independent random heads (0.56 with a causal mask, [head_analysis.md](head_analysis.md)).

### Masks, padding and length

Means over every third layer (`pretrained_conditions.csv`), in the order GPT-2, SmolLM2, Qwen2.5:

| Condition | Entropy, nats | Normalised entropy | First token | Mean distance |
|---|---|---|---|---|
| 32 tokens | 1.27, 1.27, 1.25 | 0.48, 0.48, 0.47 | 0.49, 0.47, 0.50 | 9.0, 9.6, 9.5 |
| 128 tokens | 1.83, 1.90, 1.80 | 0.47, 0.49, 0.46 | 0.40, 0.37, 0.41 | 32, 36, 33 |
| 512 tokens | 2.31, 2.42, 2.18 | 0.44, 0.46, 0.42 | 0.35, 0.32, 0.37 | 109, 132, 115 |
| 128 tokens, causal mask ignored in the normalisation | as above | 0.38, 0.39, 0.37 | as above | as above |
| 128 tokens, last quarter padding | 1.72, 1.78, 1.71 | 0.47, 0.49, 0.47 | 0.42, 0.38, 0.42 | 25, 28, 26 |
| The same, padding queries not excluded | 1.82, 1.89, 1.77 | 0.47, 0.48, 0.46 | 0.42, 0.38, 0.44 | 36, 41, 39 |

* Entropy grows with the length because there are more keys. The normalised entropy changes by less than 0.06 between 32 and 512 tokens. Unnormalised entropies of sequences with different lengths should not be compared.
* Normalising by the full length instead of the number of admissible keys makes causal attention look a fifth more concentrated than it is.
* Rows of padding queries are valid distributions, but meaningless. Including them raises the mean distance by almost half.

## Patterns of single heads

Number of heads with more than half of their weight on a target, natural language (`pretrained_heads.csv`):

| | GPT-2, 144 | SmolLM2, 270 | Qwen2.5, 336 |
|---|---|---|---|
| First token | 69 | 86 | 114 |
| 8 most recent tokens | 34 | 42 | 83 |
| Previous token | 2 | 4 | 6 |
| Earlier copies of the current token | 0 | 0 | 0 |
| Token *after* an earlier copy, in the repeated phrase | 9 | 13 | 18 |

Largest value of a single head, mean ± standard deviation over the samples (`pretrained_categories.csv`; L4H11 is head 11 of layer 4, both counted from zero):

| Pattern, category | Uniform | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|---|
| Previous token, natural language | 0.035 | L4H11: 0.999 ± 0.0002 | L16H0: 0.706 ± 0.008 | L8H7: 0.847 ± 0.008 |
| Previous token, random tokens | 0.035 | L4H11: 0.988 ± 0.006 | L16H0: 0.867 ± 0.010 | L8H7: 0.924 ± 0.005 |
| First token, natural language | 0.035 | L5H1: 0.979 ± 0.008 | L18H8: 1.000 ± 0.00001 | L11H13: 1.000 ± 0.00001 |
| Repeated tokens, key-value | 0.16 | L0H5: 0.846 ± 0.003 | L5H6: 0.824 ± 0.014 | L3H0: 0.868 ± 0.026 |
| Token after a copy, repeated phrase | 0.053 | L5H5: 0.956 ± 0.015 | L18H6: 0.963 ± 0.004 | L16H3: 0.995 ± 0.003 |

* **The same heads show the same pattern in different categories**, also for random tokens, which carry no meaning. Spearman correlation over the heads between natural language and another category (`pretrained_consistency.csv`): weight on the previous token
  0.92, 0.88 and 0.94 for source code and 0.83, 0.78 and 0.90 for random tokens (GPT-2, SmolLM2, Qwen2.5). The order is less stable for the weight on the first token, 0.63, 0.45 and 0.80 for random tokens. For the repeated token the order of the entropies is unrelated to prose
  (0.11, −0.42, −0.29).
* **The pattern depends on the input.** L5H1 in GPT-2 attends to the first token in prose (0.98) and to the token after an earlier copy in the repeated phrase (0.92). Heads that attend to the token after an earlier copy resemble the *induction heads* of Olsson et al. (2022). Only this attention pattern was
  measured here, not their function.
* **Repeated token.** All tokens are equal. In SmolLM2 and Qwen2.5, whose attention sees positions only through the *relative* rotary angles, the attention becomes nearly uniform (normalised entropy 0.97 and 0.95), and the preference for the first token vanishes (0.033). In a causal model without absolute positions, equal tokens
  have equal hidden states at every position, so the first token cannot be recognised. GPT-2 has learned absolute positions and keeps its preference (0.44). This is a direct effect of the position encoding and the only comparison between the models here that follows from their architecture.
* **Dependence on positions.** For some heads the weights hardly change between texts: the smallest Jensen-Shannon divergence between two samples is 0.0004 in GPT-2 (L4H11, which attends to the previous token) and below 0.0001 in the other two (heads fixed on the first token). See `pretrained_position.csv`.

### Retrieval prompts

Does the last query attend to the token that the model has to reproduce? (`pretrained_retrieval.csv`)

| | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Long range, distance about 120: correct answers | 8 of 8 | 8 of 8 | 8 of 8 |
| Largest weight of a head on the source token | 0.88 | 0.83 | 0.91 |
| Mean weight over all heads (uniform 0.008) | 0.061 | 0.039 | 0.067 |
| Key-value, distance about 63: correct answers | 6 of 8 | 5 of 8 | 4 of 8 |
| Largest weight of a head on the source token | 0.87 | 0.86 | 0.70 |
| Mean weight over all heads (uniform 0.008) | 0.025 | 0.010 | 0.017 |

A few heads attend strongly to the source at a distance of 120 tokens. In the key-value prompts they do so **also when the answer is wrong**: in GPT-2, L5H1 has the largest weight in all eight samples, including both failures. Attention to the right place is not sufficient for the right answer.
Eight samples per cell do not support statements about accuracy.

## Removal of heads

The output $H_i$ of a head is set to zero before $W_O$. Later layers see the changed hidden states. Nothing is retrained. The scores that select heads come from four natural and four code samples, the effects from the other eight samples of these categories. Effects per text: relative change of the
layer output, KL divergence $\mathrm{KL}(p \,\|\, p')$ of the next-token distribution in nats, and change of the mean next-token loss.

### Every head on its own

All 750 heads (`head_ablation_single.csv`):

| | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| KL, median over the heads | 0.0086 | 0.0050 | 0.0038 |
| KL, 90th percentile | 0.058 | 0.016 | 0.016 |
| KL, largest | 2.01 (L0H0) | 0.248 (L0H8) | 0.558 (L2H5) |
| Share of the largest tenth of the heads in the sum of all KL | 75 % | 50 % | 56 % |
| Loss change, median | 0.011 | 0.0056 | 0.0021 |
| Heads whose removal *lowers* the loss | 13 % | 12 % | 29 % |

* **Most heads hardly matter on their own, a few matter much**, and the largest effects are in the first layers. This agrees with Michel et al. (2019) and Voita et al. (2019), who studied other models and tasks.
* **Attention to the first token carries little.** In SmolLM2, L18H8 has the strongest preference for the first token of all heads and the *smallest* effect of all 270 (KL 0.0002). In Qwen2.5, L11H13 has rank 328 of 336.
* **A clear pattern is not importance on other inputs.** L16H3 in Qwen2.5 is the clearest head for repeated phrases and ranks 333 of 336 on these texts, which contain few repetitions. On repeated phrases its effect was not measured.
* Loss changes vary strongly between texts: for L0H0 in GPT-2 it is 2.04 ± 0.96, for L2H5 in Qwen2.5 0.43 ± 0.59.

Spearman correlation between a statistic of a head and the KL divergence after its removal (`head_ablation_correlation.csv`):

| Statistic | | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|---|
| Normalised entropy | all heads | 0.39 | 0.42 | 0.27 |
| | within a layer | 0.28 ± 0.35 | 0.21 ± 0.42 | 0.21 ± 0.34 |
| Similarity to the other heads | all heads | −0.50 | −0.49 | −0.65 |
| | within a layer | −0.07 ± 0.32 | −0.46 ± 0.30 | −0.37 ± 0.41 |
| Weight on the first token | all heads | −0.60 | −0.39 | −0.53 |
| | within a layer | −0.28 ± 0.34 | −0.40 ± 0.42 | −0.56 ± 0.25 |
| Norm of $H_i W_O^{(i)}$ | within a layer | 0.68 ± 0.18 | 0.71 ± 0.23 | 0.72 ± 0.25 |
| Change of the layer output | within a layer | 0.67 | 0.76 | 0.75 |

*Within a layer* is the mean ± standard deviation of the correlation over the layers, each with only 9 to 14 heads. The norm of the contribution of a head predicts its effect better than any statistic of its attention weights. The weights alone do not know the size of the values.

### A third of the heads of a layer

Four, three and four heads are removed from one layer at a time (`head_ablation_groups.csv`). Median over the layers of the KL divergence in nats; *random* is the mean of five draws:

| Selection | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Random | 0.038 | 0.018 | 0.022 |
| Highest entropy | 0.043 | 0.016 | 0.024 |
| Lowest entropy | 0.030 | 0.016 | 0.025 |
| Highest similarity | 0.028 | 0.014 | 0.014 |
| Lowest similarity | 0.048 | 0.031 | 0.027 |
| Layers in which removing similar heads has the smaller effect | 6 of 12 | 27 of 30 | 19 of 24 |
| Layers in which removing high entropy has the smaller effect | 3 of 12 | 14 of 30 | 9 of 24 |

Median change of the loss, in nats:

| Selection | GPT-2 | SmolLM2 | Qwen2.5 |
|---|---|---|---|
| Random | 0.068 | 0.020 | 0.014 |
| Highest entropy | 0.061 | 0.020 | 0.013 |
| Lowest entropy | 0.040 | 0.017 | 0.015 |
| Highest similarity | 0.045 | 0.012 | 0.007 |
| Lowest similarity | 0.090 | 0.039 | 0.017 |

* **Similar heads are cheaper to remove than dissimilar ones** in SmolLM2 and, less clearly, in Qwen2.5. In GPT-2 the KL divergence shows no difference (6 of 12 layers).
* **Entropy is not a useful criterion.** Neither direction is consistently better than a random choice.
* **Weight similarity is not redundancy.** Part of the advantage of similar heads comes from what they share: attention to the first token, where little is transferred. And exceptions are expensive. In layer 2 of Qwen2.5, the four most *similar* heads include L2H5, and removing them causes a KL divergence of 0.65,
  the third-largest value of all groups in this model.
* **Means and medians disagree**, because single groups dominate the mean: a random draw in layer 0 of GPT-2 that contains L0H0 costs 2.12 nats. In the means, random removal looks *worse* than every strategy in GPT-2 (0.125 against at most 0.064). That reflects two draws in one layer.
* For the random groups, the joint effect is close to the sum of the single effects in the median (ratio 0.92, 1.00 and 1.02), but the ratio ranges from 0.41 to 2.21 (5th to 95th percentile over the models).

## Limitations

* Eight texts, two categories, 128 tokens. Heads that matter for other inputs appear unimportant here.
* Zero is not a neutral value. It moves the input of the next layer away from what the network saw in training. Replacing the output by its mean would give other numbers.
* Later layers can compensate for a removed head, so a small effect does not prove that a head is unused.
* Groups are removed within one layer. Nothing follows for the removal of heads from the whole network, or for pruning with retraining.
* Correlations over all heads mix differences between layers and differences between heads. The heads of one model are not independent samples.

## References

* S. Jain, B. C. Wallace. Attention is not Explanation. NAACL 2019. [arXiv:1902.10186](https://arxiv.org/abs/1902.10186)
* P. Michel, O. Levy, G. Neubig. Are Sixteen Heads Really Better than One? NeurIPS 2019. [arXiv:1905.10650](https://arxiv.org/abs/1905.10650)
* C. Olsson et al. In-context Learning and Induction Heads. 2022. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895)
* E. Voita, D. Talbot, F. Moiseev, R. Sennrich, I. Titov. Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned. ACL 2019. [arXiv:1905.09418](https://arxiv.org/abs/1905.09418)
* G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. Efficient Streaming Language Models with Attention Sinks. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
