# Benchmark Methodology

The benchmarks characterise *this NumPy implementation* on one CPU. They show how its cost
changes with the configuration. They do not predict the performance of optimised kernels on
GPUs or other accelerators, where memory bandwidth, cache behaviour and parallelism differ.

## Theoretical and measured quantities

Columns whose name starts with `theory_` are computed from closed formulas in
`benchmarks/complexity.py`; see [computational_complexity.md](computational_complexity.md).
Columns that start with `measured_`, latencies and errors are measurements.

## Latency

* Wall-clock time from `time.perf_counter` around one complete forward call, including input
  validation and the construction of masks. Layers and inputs are created beforehand.
* Two warm-up calls are discarded, followed by 20 timed calls. Mean, median, sample standard
  deviation, 95th percentile (linear interpolation) and minimum are stored. With 20 samples
  the 95th percentile is determined by the two slowest calls and is only a rough estimate.
* Variants to be compared are called in turn within every repetition, so that slow drifts of
  clock frequency or background load affect all of them alike.
* The garbage collector is disabled while timing.
* Throughput is batch size times sequence length divided by the median latency.
* All timings run in one process, one after another, without other benchmark processes.

**Threads.** Importing `benchmarks` sets the BLAS thread count to one before NumPy is loaded,
unless the environment specifies another value. The active count is read back from the OpenBLAS
library and stored. One thread makes the measurements less dependent on scheduling and makes
operation counts comparable with time; multi-threaded latencies will be lower.

**Environment.** CPU model, operating system, Python, NumPy and BLAS versions and the thread
count are stored next to the results in `*_environment.csv`.

## Memory

`benchmarks/memory.py` uses `tracemalloc`, to which NumPy reports its buffers. The peak covers
all arrays allocated during a call, including the results, but neither the input and the weights,
which exist beforehand, nor work buffers inside BLAS. It is not the resident set size. Memory and
latency are measured in separate calls, because tracing slows down execution.

## Numerical error

Weights and inputs are drawn as float16 numbers and widened, so all dtypes evaluate exactly the
same problem. The error is the largest absolute difference of the layer output

* from the float64 result, for float16 and float32;
* from an independent float64 evaluation with physically replicated KV heads, for float64 and
  lengths up to 512. Longer float64 cells carry no error value.

## Configurations

**Architecture grid** (`architecture_grid.csv`). Model dimensions 128, 256, 512, 768; query heads
4, 8, 16; KV heads 1, 2, 4, 8, 16; lengths 64 to 2048; batch sizes 1, 4, 8; float16, float32,
float64. Of 15 head combinations, 12 are valid. The other three, (4, 8), (4, 16) and (8, 16),
have more KV than query heads. The remaining 2592 cells were all evaluated for theoretical cost,
KV tensor size, peak memory and error. Cells with an estimated peak above 12 GiB would be
excluded and listed in `architecture_excluded.csv`; none exceeds the limit. These quantities do
not depend on timing and are computed in parallel processes.

**Architecture latency** (`architecture_latency.csv`). Timing the full grid 22 times on one thread
would take several hours. The sweep therefore covers all model dimensions, head layouts and
lengths for float32 and batch size one, and varies the batch size and the dtype separately at
$d = 512$, $T = 512$. Latency was **not** measured for the other combinations.

**Sliding window** (`sliding_window.csv`). Lengths 128 to 4096, windows 16 to 256, causal and
bidirectional, for one layer with $d = 256$ and $h = 4$, float32, batch size one.

**Backward cost** (`backward_cost.csv`). Four mechanisms with $d = 256$ and $h = 8$, lengths 64, 256 and 1024, float32, batch size one.
Inference, forward with context and backward alternate; three warm-up and 30 timed calls. Inference always runs directly after
the backward pass and is up to 30 % slower than the forward pass with context at $T = 64$, although both perform the same arithmetic. Cold caches
are the probable cause. Ratios refer to the forward pass with context.

**Blockwise attention.** The experiments measure the attention function without projections, for one head, float32 and batch size one.
`blockwise_memory.csv` varies the length (128 to 16384) at $d = 64$ and the width (32 to 256) at $T = 2048$, for four block sizes; for
$T = 16384$ only blocks of 256 are measured. Problems above 8 GiB in theory would be excluded; none was. Forward and backward pass
alternate for one implementation at a time, because keeping all contexts would occupy the memory under test: one warm-up call and 20, 7 or 3
timed calls depending on the length. In `block_size.csv` all configurations take turns, with one warm-up and 7 timed calls. The full product of lengths, widths and
block sizes was **not** measured.

### Cached decoding

* **Decoding** (`cache_decoding.csv`). Prompts of 256 and 1024 tokens, 64 new tokens, $d = 256$, $h = 8$. The methods take turns; one warm-up and 7 timed repetitions. Every step is timed. Statistics of steps pool all steps of all
  repetitions, during which the context grows by 64 tokens. The speed-up is the ratio of the median durations of the decoding phase.
* **Architectures** (`cache_architectures.csv`). One step at a fixed context: the cache is truncated by one token before every call. 60 timed calls, the head counts take turns. The capacity is twice the context, to separate logical and allocated size.
* **Context length** (`decoding_scaling.csv`). 50 timed calls for cached steps and the last query; 20, 7 or 3 for the whole prefix, depending on the length. Problems above 8 GiB in theory are excluded and listed in `decoding_scaling_excluded.csv`.
* **Windows** (`sliding_cache.csv`). 100 timed calls. Appending is timed for whole windows and divided by the number of tokens.
* **Precision** (`cache_precision.csv`). 16 tokens after the prompt, 3 replicates with different parameters and inputs.
* **Allocation** (`cache_allocation.csv`). Every append is timed, 5 repetitions after one warm-up.

Caches are filled by projecting the whole context at once, without computing outputs. The cached keys and values are those of a prefill.

**Five memory quantities** are distinguished and never added or compared as if they were the same:

| Quantity | Source | Contains |
|---|---|---|
| Logical size | `nbytes` | keys and values of stored tokens |
| Allocated size | `allocated_nbytes` | key and value buffers with unused slots |
| Mask | `mask_nbytes` | one byte per slot and sequence |
| Traced peak | `tracemalloc` | all NumPy allocations of a call, also temporary ones |
| Process peak | peak working set (Windows) or `ru_maxrss` | interpreter, libraries and all touched pages |

The process peak never decreases, so it is measured in a new process for every configuration, as the growth during the measured work after a short warm-up. It is used for the allocation strategies only. For
single steps, temporary arrays are smaller than its resolution.

**State of the processor caches.** Methods that take turns displace each other's data, and the latency of a cached step depends on it. `cache_warmth.csv` quantifies this. Latencies of cached steps should be compared within one table only.

All random numbers derive from seed 0.

## Reproduction

From the repository root, after installing the package:

```
python experiments/scaling_analysis.py   # writes experiments/results/scaling_analysis*.csv
python experiments/numerical_error.py    # writes experiments/results/numerical_error.csv
python -m experiments.architecture_comparison grid     # about 6 minutes, up to 15 GiB of memory
python -m experiments.architecture_comparison latency  # about 7 minutes
python -m experiments.sliding_window_analysis          # about 3 minutes
python -m experiments.head_analysis
python -m experiments.gradient_checking           # finite differences and precision
python -m experiments.gradient_scaling            # the gradient experiments take seconds each
python -m experiments.temperature_analysis
python -m experiments.sequence_gradient_analysis
python -m experiments.head_gradient_analysis
python -m experiments.shared_kv_gradients
python -m experiments.learning_experiment         # about 30 seconds
python -m experiments.backward_cost               # timing, needs an idle machine
python -m experiments.online_softmax_analysis
python -m experiments.blockwise_validation        # about 30 seconds
python -m experiments.blockwise_memory_scaling    # about 2 minutes, up to 5 GiB of memory, needs an idle machine
python -m experiments.block_size_analysis         # about 3 minutes, needs an idle machine
python -m experiments.recomputation_analysis      # about 1 minute, needs an idle machine
python -m experiments.blockwise_learning          # about 2 minutes
python -m experiments.cache_benchmark             # the cache experiments take 2 minutes together,
python -m experiments.decoding_scaling            # need an idle machine and up to 3 GiB of memory
python -m experiments.sliding_cache_analysis
python -m experiments.cache_precision
python -m experiments.cache_allocation
python -m experiments.pretrained_common --download           # 1.8 GB of models, once
python -m experiments.pretrained_common                      # needs the extra "pretrained", like all below
python -m experiments.pretrained_reconstruction              # the pretrained experiments take one to three minutes each
python -m experiments.pretrained_gradient_analysis           # and run the three models in parallel
python -m experiments.pretrained_attention_analysis
python -m experiments.pretrained_decoding_validation
python -m experiments.pretrained_decoding_validation --latency   # needs an idle machine
python -m experiments.head_ablation                          # about 20 minutes, up to 20 GB of memory
```

Theoretical columns and head statistics are deterministic. Peak memory varies by a few
kilobytes, errors vary with the BLAS kernel, and latencies vary with the machine and its load.
