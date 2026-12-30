# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-30

### Added

* **Core.** Masked softmax, scaled dot-product attention, projections, self-, causal and cross-attention, boolean
  masks, and defined behaviour for float16, float32, float64, NaN, infinity and overflow.
* **Architectures.** Multi-head, multi-query, grouped-query and sliding-window attention, each with a dense
  or replicated reference. Head analysis and architecture benchmarks.
* **Differentiation.** Manually derived backward passes of all full-sequence mechanisms, softmax VJP, JVP and
  Jacobian, central differences, gradient experiments and a key-value retrieval task trained with them.
* **Memory-efficient attention.** Online softmax with streaming and merging, blockwise forward and backward
  passes with recomputation, memory and latency measurements.
* **Decoding.** Key/value cache with fixed or growing capacity, ring buffer for sliding windows, prefill,
  token-by-token and chunked decoding, blockwise evaluation with a cache.
* **Pretrained models.** Adapters for the attention layers of GPT-2, SmolLM2-135M and Qwen2.5-0.5B, rotary position
  encoding, recording of the activations of the reference, statistics of attention patterns, head removal, and
  experiments on reconstruction, gradients, decoding, attention patterns and ablation. PyTorch and
  Transformers are optional (`pretrained` extra).
* **Reports.** `docs/final_research_report.md`, `docs/pretrained_model_analysis.md` and `docs/head_specialization.md`.
* `CITATION.cff`, `CONTRIBUTING.md`, `RELEASE_NOTES.md` and a workflow for the slow optional experiments.
