# Beyond Attention Is All You Need 1.0.0

A NumPy reference implementation of attention, written to be read and verified. It is not an optimised GPU kernel, an inference engine or a language model.

## Mechanisms

* Scaled dot-product, self-, causal and cross-attention; multi-head, multi-query, grouped-query and sliding-window attention
* Online softmax and blockwise attention with linear memory, forward and backward
* Key/value caches with fixed or growing capacity, ring buffer, prefill, single-token and chunked decoding
* Manually derived gradients of all full-sequence mechanisms, numerical gradient checks
* Statistics of attention heads and gradients, head removal
* Adapters for the attention layers of GPT-2, SmolLM2-135M and Qwen2.5-0.5B (optional dependencies)

## Validation

* 1,409 offline tests and 15 tests with real weights pass. Without PyTorch and Transformers, the tests that need them are skipped.
* Every mechanism is compared with loops, central differences and, where a counterpart exists, PyTorch: at most 10.1 ε for the gradients in float64.
* All 66 attention layers of the three pretrained models are reproduced with a median relative error of about 1e-6 in float32, including the gradients of the language-model loss and cached decoding.

The full account is in the [final research report](https://github.com/mizgindemirr/Beyond-Attention-is-All-You-Need/blob/v1.0.0/docs/final_research_report.md).

## Requirements

Python 3.10 or later and NumPy 1.26 or later. The extra `reference` adds PyTorch, the extra `pretrained` PyTorch and Transformers (Python 3.11 or later).

## Compatibility

The public interface consists of the names in `__all__` of `attention`, `attention.analysis` and `attention.backward`, and the documented functions of `attention.analysis.pretrained`. `experiments/`, `benchmarks/` and
modules with a leading underscore are not part of it and are not in the wheel.

## Known limitations

* Measurements come from one processor with one BLAS library. Nothing was measured on a GPU.
* The blockwise backward pass loses the relative, not the absolute, accuracy of queries with nearly one-hot weights.
* The adapters reject scaled rotary encodings, sliding windows and all other model types.
* The findings about pretrained models rest on three small models and eight short texts per category.
* The offline tests pass on Windows and Linux with Python 3.10 to 3.13. The experiments, and the tests with real weights, ran on Windows with Python 3.12 only.
