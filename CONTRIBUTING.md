# Contributing

This is a reference implementation. A change is welcome if it makes the code more correct, clearer or better
validated. Speed is secondary, and a faster variant must agree with the simple one in a test.

## Out of scope

Automatic differentiation, complete Transformer models and training, GPU kernels, distributed inference, paged or
quantised caches, speculative decoding and serving.

## Setup

```
python -m pip install -e ".[test]"        # unit tests, NumPy only
python -m pip install -e ".[reference]"   # adds the comparisons with PyTorch
python -m pip install -e ".[pretrained]"  # adds pretrained models, needs Python 3.11
```

## Tests

```
python -m pytest                 # offline; tests of missing optional packages are skipped
python -m pytest -m pretrained   # real weights from the local cache, never downloads
```

* The package itself imports NumPy only. PyTorch and Transformers are imported inside the functions of
  `attention/analysis/pretrained.py` that need them.
* Every numerical claim needs a test against something independent: a hand calculation, a loop, central
  differences or PyTorch. State where a tolerance comes from, and do not widen one to make a test pass.
* NumPy runtime warnings are errors.

## Conventions

* Shapes are `(..., heads, length, dimension)`. Masks are boolean and `True` means *may attend*.
* Operands of different dtypes are rejected, not converted. float16 is accumulated in float32.
* Invalid values raise `ValueError`, invalid types `TypeError` and numerical overflow `FloatingPointError`.
* Lines have at most 100 characters in Python files. Code, comments and documents are in English.

## Experiments

Scripts in `experiments/` use fixed seeds and write CSV files to `experiments/results/`. If you change a script, run it
again and update every document that quotes its results. Timing experiments need an otherwise idle machine. State the
environment, the number of repeats and what the result does *not* show. Never commit model weights.
