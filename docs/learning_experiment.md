# Learning Experiment

Purpose: to show that the manual gradients are sufficient to train attention layers from random weights with plain gradient descent. It is not
a benchmark of architectures and makes no statement about language models.

## Task

Associative recall. A sequence contains $N = 8$ pair tokens and one query token:

* pair token: one-hot key ($K = 16$) concatenated with a one-hot value ($V = 8$);
* query token: one of the keys of the sequence, value part zero.

The label is the value paired with the queried key *in this sequence*. Keys within a sequence are distinct, values are drawn anew for every
sequence, and the queried position is uniform. There are no position encodings.

## Model and optimisation

One causal attention layer without bias, $d = 24$, four heads with $d_k = d_v = 8$, and $W_O$. The last eight coordinates of the output at the query
position are the logits. There is no feed-forward network, normalisation or residual connection.

Loss: mean cross-entropy $L = -\frac1B \sum_b \ln \mathrm{softmax}(\ell_b)_{y_b}$, with gradient
$\partial L/\partial \ell_b = (\mathrm{softmax}(\ell_b) - \mathrm{onehot}(y_b))/B$. This is the upstream gradient at the last position; it is zero elsewhere.

Update: $W \leftarrow W - \eta\, \partial L / \partial W$, without momentum or weight decay. 3000 steps, batch size 64, $\eta = 1$, float64. $\eta$ was chosen among
0.3, 1 and 3 with seed 100, using multi-head and multi-query attention. The reported seeds are 0 to 4; each determines data, initial weights and batch order.

## Guards against leakage and shortcuts

| Risk | Control |
|---|---|
| Overlap of training and validation | 8192 training and 2048 validation sequences; no two contain the same set of pairs, checked at run time |
| Memorised key-value associations | one value per key never occurs with it in training or validation; the *held-out* set has only such targets |
| Constant output | accuracy of the best constant prediction |
| Ignoring the query | accuracy of the most frequent value in the sequence, and a model trained *blind*, with the query key removed |
| Position | targets are uniform over positions, and the layer has no position information |
| Not reacting to the query | the trained model is evaluated with the query redirected to another key of the sequence |

## Results

Accuracy in percent, mean ± standard deviation over five seeds. Predictors that ignore the query reach: constant 13.6 ± 0.3 %, bag of values 32.7 ± 0.6 %. Chance is 12.5 %.

| Model | Parameters | Untrained | Train | Validation | Held-out pairs | Validation loss |
|---|---|---|---|---|---|---|
| Multi-head, $g=4$ | 3,072 | 11.9 ± 2.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.7 | 4.9e-4 ± 1.9e-4 |
| Grouped-query, $g=2$ | 2,304 | 11.2 ± 1.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.2 | 4.5e-4 ± 2.7e-4 |
| Multi-query, $g=1$ | 1,920 | 13.8 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.1 | 2.1e-4 ± 1.5e-5 |
| Sliding window, $W=5$ | 3,072 | 12.2 ± 1.7 | 61.1 ± 1.9 | 56.5 ± 0.8 | 45.7 ± 0.6 | 1.02 ± 0.007 |
| Multi-head, blind | 3,072 | 11.8 ± 2.7 | 33.7 ± 1.7 | 32.6 ± 0.7 | 34.6 ± 1.7 | 1.71 ± 0.01 |

Redirected query, validation set:

| Model | Scored against the new key | Scored against the old label | Weight on the target | Weight on the query token |
|---|---|---|---|---|
| Multi-head, $g=4$ | 100.0 ± 0.0 | 12.0 ± 0.4 | 0.464 ± 0.002 | 0.423 ± 0.02 |
| Grouped-query, $g=2$ | 100.0 ± 0.0 | 12.0 ± 0.4 | 0.439 ± 0.008 | 0.405 ± 0.01 |
| Multi-query, $g=1$ | 100.0 ± 0.0 | 12.0 ± 0.4 | 0.42 ± 0.02 | 0.406 ± 0.01 |
| Sliding window, $W=5$ | 57.3 ± 1.2 | 13.0 ± 0.2 | not evaluated | not evaluated |

Validation accuracy in percent during training, mean over seeds:

| Model | step 0 | step 100 | step 200 | step 300 | step 500 | step 1000 | step 2000 | step 3000 |
|---|---|---|---|---|---|---|---|---|
| Multi-head, $g=4$ | 11.9 | 33.3 | 36.1 | 46.2 | 99.8 | 100.0 | 100.0 | 100.0 |
| Grouped-query, $g=2$ | 11.2 | 33.1 | 38.8 | 75.7 | 99.9 | 100.0 | 100.0 | 100.0 |
| Multi-query, $g=1$ | 13.7 | 33.1 | 44.8 | 97.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| Sliding window, $W=5$ | 12.2 | 27.0 | 27.8 | 29.2 | 34.0 | 56.9 | 56.6 | 56.5 |
| Multi-head, blind | 11.8 | 32.3 | 32.3 | 33.0 | 32.6 | 33.2 | 32.8 | 32.6 |

## Interpretation

* **The gradients train the layers.** All three fully connected variants go from chance to at least 99.99 % on unseen sequences.
* **The solution is retrieval, not memorisation.** Held-out pairs are answered with at least 99.4 % accuracy on average over the seeds, although their combination never occurred. If
  the query is redirected, the answer follows the new key; agreement with the old label drops to 12 %, the rate at which two independent
  values coincide. The held-out accuracy is slightly lower than on validation data, so a weak prior against the
  missing combinations was learned.
* **Without the query, the shortcut is all that can be learned.** The blind model reaches 32.6 %, the accuracy of the bag-of-values predictor.
  The full models pass through this plateau (about 33 % at step 100) before they learn to match keys.
* **The window limits what can be retrieved.** With $W = 5$ the query sees four of eight pairs. If the target is outside, the best guess is one of the
  seven values allowed for the key: $\tfrac12 + \tfrac12 \cdot \tfrac17 = 57.1$ % at most. The model reaches 56.5 %. On held-out targets the prior is always wrong, which
  leaves at most 50 %; it reaches 45.7 %. This gap is the effect of missing context, not of the gradients.
* **Attention.** The weight on the target is only 0.42 to 0.46, because the query token contains the same key and receives nearly the same
  weight (0.41 to 0.42). It carries no value, so it scales the logits without changing their order. This is a property of the task encoding.

## Blockwise attention

The same runs with blockwise instead of dense attention reproduce losses and accuracies up to rounding; see
[memory_scaling_analysis.md](memory_scaling_analysis.md#training).

## Limitations

* One small synthetic task with one-hot inputs. $W_Q W_K^\top$ only has to approximate a multiple of the identity on 16 keys.
* Multi-query attention learns fastest here. The variants differ in initial distribution (Glorot limits depend on the
  matrix shape) and in the accumulated KV gradients at equal $\eta$, and $\eta$ was not tuned per variant. The experiment
  does not support a ranking.
* The spread covers five seeds. The number of steps was fixed in advance; there is no early stopping.

Produced by `python -m experiments.learning_experiment` (about 30 s with six processes): `learning_curves.csv`, `learning_summary.csv`.
