r"""Attention layers of pretrained language models, evaluated by this package.

Requires the optional dependencies PyTorch and Transformers (``pip install
"attention-from-scratch[pretrained]"``) for loading a model and recording its activations. They
are imported on use only; :class:`PretrainedAttention` itself computes with NumPy.

Supported are the attention modules of three model types, which differ as follows.

=========== ============================= ======= =========================== ==============
type        projections                   bias    positions                   key/value heads
=========== ============================= ======= =========================== ==============
``gpt2``    one fused ``(d, 3 d)`` matrix  all     learned, added to the input ``g = h``
``llama``   separate                      none    rotary, on ``Q`` and ``K``  ``g < h``
``qwen2``   separate                      Q, K, V rotary, on ``Q`` and ``K``  ``g < h``
=========== ============================= ======= =========================== ==============

Anything else, including variants of these types with other scale factors, scaled rotary
frequencies or sliding windows, is rejected instead of being evaluated approximately.

Two statements have to be kept apart when results are compared with the reference:

* the *attention core* maps position-encoded queries and keys, and values, to weights and head
  outputs, see :meth:`PretrainedAttention.attend`;
* the *layer* also contains the projections and the position encoding, see
  :meth:`PretrainedAttention.forward`.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from attention._heads import layer_mask, merge_heads, split_heads
from attention._numerics import FloatArray, accumulation_dtype, as_float_array, round_result
from attention.analysis.ablation import head_indices
from attention.backward import (
    LayerContext,
    LayerGradients,
    grouped_query_attention_backward,
    linear_projection_backward,
    scaled_dot_product_attention_forward,
)
from attention.blockwise import BlockwiseAttention, BlockwiseResult, blockwise_attention
from attention.cache import KVCache
from attention.decoding import CachedAttention
from attention.functional import AttentionResult, dot_product_scores
from attention.grouped_query import GroupedQueryAttention, merge_groups
from attention.multi_head import MultiHeadAttention
from attention.projections import LinearProjection, QKVProjection
from attention.sliding_cache import SlidingKVCache


@dataclass(frozen=True)
class ModelCard:
    """A model at a fixed revision of its repository on the Hugging Face Hub."""

    repository: str
    revision: str
    license: str


MODELS = {
    "gpt2": ModelCard(
        "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", "MIT"
    ),
    "smollm2-135m": ModelCard(
        "HuggingFaceTB/SmolLM2-135M",
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "Apache-2.0",
    ),
    "qwen2.5-0.5b": ModelCard(
        "Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "Apache-2.0"
    ),
}


class AttentionTrace(NamedTuple):
    """Intermediate values of one attention layer, in the order of their computation.

    With ``B`` sequences of ``T`` new and ``S`` readable tokens, ``h`` query and ``g`` key/value
    heads: ``inputs`` ``(B, T, d)``; ``query`` ``(B, h, T, d_k)``, ``key`` ``(B, g, T, d_k)`` and
    ``value`` as projected; ``encoded_query`` and ``encoded_key`` after the position encoding,
    equal to the former without one; ``scores`` and ``weights`` ``(B, h, T, S)``; ``heads``
    ``(B, h, T, d_v)``; ``concatenated`` ``(B, T, h*d_v)``; ``output`` ``(B, T, d)``.
    """

    inputs: Any
    query: Any
    key: Any
    value: Any
    encoded_query: Any
    encoded_key: Any
    scores: Any
    weights: Any
    heads: Any
    concatenated: Any
    output: Any


def rotary_embedding(
    length: int,
    dim: int,
    theta: float,
    *,
    start_position: int = 0,
    dtype: DTypeLike = np.float32,
) -> tuple[FloatArray, FloatArray]:
    r"""Return the cosines and sines ``(length, dim/2)`` of the rotary angles.

    The angle of position ``t`` and pair ``i`` is :math:`t \, \theta^{-2i/d}` (Su et al., 2021).
    The reference models evaluate it in float32 for every dtype of the model, hence the default.
    """
    if dim < 2 or dim % 2:
        raise ValueError(f"the rotary dimension must be even and positive, got {dim}")
    exponent = np.arange(0, dim, 2).astype(dtype) / np.asarray(dim, dtype)
    frequency = 1 / np.asarray(theta, dtype) ** exponent
    position = np.arange(start_position, start_position + length).astype(dtype)
    angle = position[:, np.newaxis] * frequency
    return np.cos(angle), np.sin(angle)


def apply_rotary(
    x: ArrayLike, cosine: FloatArray, sine: FloatArray, *, inverse: bool = False
) -> FloatArray:
    """Rotate ``x`` ``(..., L, d)`` in the planes of the components ``i`` and ``i + d/2``.

    This is the component order of the Transformers library. The original formulation rotates
    neighbouring components; weights of one order must not be used with the other. The rotation
    is orthogonal, so ``inverse=True`` also maps the gradient of the result to that of ``x``.
    """
    array = as_float_array(x, "x")
    work = array.astype(accumulation_dtype(array.dtype), copy=False)
    first, second = np.split(work, 2, axis=-1)
    c, s = cosine.astype(work.dtype, copy=False), sine.astype(work.dtype, copy=False)
    if inverse:
        s = -s
    rotated = np.concatenate((first * c - second * s, second * c + first * s), axis=-1)
    return round_result(rotated, array.dtype, "rotary encoding")


@dataclass(frozen=True, eq=False)
class PretrainedAttention:
    """One causal attention layer of a pretrained model with its position encoding.

    Attributes
    ----------
    layer:
        Multi-head or grouped-query layer holding the weights. Called directly it evaluates
        attention *without* the rotary encoding.
    rope_theta:
        Base of the rotary encoding of queries and keys, or ``None``.
    """

    layer: MultiHeadAttention | GroupedQueryAttention
    rope_theta: float | None = None

    def __post_init__(self) -> None:
        if not self.layer.causal:
            raise ValueError("the layers of the supported models are causal")

    @property
    def projections(
        self,
    ) -> tuple[LinearProjection, LinearProjection, LinearProjection, LinearProjection]:
        """``W_Q, W_K, W_V, W_O`` with their biases."""
        if isinstance(self.layer, MultiHeadAttention):
            p = self.layer.projection
            return p.query, p.key, p.value, self.layer.output_projection
        return self.layer.query, self.layer.key, self.layer.value, self.layer.output

    @property
    def num_heads(self) -> int:
        """Number of query heads ``h``."""
        return self.layer.num_heads

    @property
    def num_kv_heads(self) -> int:
        """Number of key/value heads ``g``."""
        return getattr(self.layer, "num_kv_heads", self.layer.num_heads)

    def project(self, x: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return queries ``(B, h, T, d_k)``, keys ``(B, g, T, d_k)`` and values, unencoded."""
        counts = (self.num_heads, self.num_kv_heads, self.num_kv_heads)
        query, key, value = (
            split_heads(projection(x), count)
            for projection, count in zip(self.projections, counts)
        )
        return query, key, value

    def encode(
        self, *operands: FloatArray, start_position: int = 0, inverse: bool = False
    ) -> tuple[FloatArray, ...]:
        """Apply the rotary encoding, if any, to arrays ``(..., T, d_k)`` of equal length."""
        if self.rope_theta is None:
            return operands
        *_, length, d_k = operands[0].shape
        angles = rotary_embedding(
            length, d_k, self.rope_theta, start_position=start_position
        )
        return tuple(apply_rotary(x, *angles, inverse=inverse) for x in operands)

    def attend(
        self,
        query: ArrayLike,
        key: ArrayLike,
        value: ArrayLike,
        *,
        key_padding_mask: ArrayLike | None = None,
    ) -> AttentionResult:
        """Evaluate the attention core on *encoded* queries and keys.

        Shapes as in :class:`AttentionTrace`. Returns the head outputs ``(B, h, T, d_v)`` and
        the weights ``(B, h, T, S)``.
        """
        result, _ = self._attend(query, key, value, key_padding_mask)
        return AttentionResult(merge_groups(result.output), merge_groups(result.weights))

    def attend_blockwise(
        self,
        query: ArrayLike,
        key: ArrayLike,
        value: ArrayLike,
        *,
        key_padding_mask: ArrayLike | None = None,
        **options: Any,
    ) -> BlockwiseResult:
        """Evaluate the attention core with :func:`attention.blockwise_attention`.

        ``options`` are its block sizes and ``return_weights``.
        """
        if key_padding_mask is not None:
            key_padding_mask = np.asarray(key_padding_mask)[..., np.newaxis, np.newaxis, :]
        output, weights = blockwise_attention(
            *self._fold(query, key, value),
            causal=True,
            key_padding_mask=key_padding_mask,
            **options,
        )
        return BlockwiseResult(
            merge_groups(output), None if weights is None else merge_groups(weights)
        )

    def forward(
        self,
        x: ArrayLike,
        *,
        key_padding_mask: ArrayLike | None = None,
        start_position: int = 0,
    ) -> tuple[AttentionTrace, LayerContext]:
        """Evaluate the whole layer and return all intermediate values.

        ``x`` ``(B, T, d)`` is the input of the attention module, i.e. the hidden state *after*
        the layer normalisation that precedes it. The second result is for :meth:`backward`.
        """
        inputs = as_float_array(x, "x")
        query, key, value = self.project(inputs)
        encoded_query, encoded_key = self.encode(query, key, start_position=start_position)
        result, attention = self._attend(encoded_query, encoded_key, value, key_padding_mask)
        heads = merge_groups(result.output)
        concatenated = merge_heads(heads)
        *qkv, output = self.projections
        trace = AttentionTrace(
            inputs,
            query,
            key,
            value,
            encoded_query,
            encoded_key,
            merge_groups(dot_product_scores(*self._fold(encoded_query, encoded_key))),
            merge_groups(result.weights),
            heads,
            concatenated,
            output(concatenated),
        )
        context = LayerContext(inputs, None, *qkv, output, attention, result.output)
        return trace, context

    def backward(
        self, context: LayerContext, grad_output: ArrayLike, *, start_position: int = 0
    ) -> LayerGradients:
        """Return the gradients for ``grad_output``, the gradient of the layer output.

        In ``attention`` of the result, ``query`` and ``key`` belong to the encoded operands,
        the inputs of the attention core. ``start_position`` must be that of the forward pass.
        """
        gradients = grouped_query_attention_backward(context, grad_output)
        if self.rope_theta is None:
            return gradients
        inner = gradients.attention
        raw = self.encode(
            inner.query, inner.key, start_position=start_position, inverse=True
        )
        parts = [
            linear_projection_backward(projection, context.x, merge_heads(gradient))
            for projection, gradient in zip(self.projections, (*raw, inner.value))
        ]
        return gradients._replace(
            input=sum(part.input for part in parts),
            query=parts[0].parameters,
            key=parts[1].parameters,
            value=parts[2].parameters,
        )

    def cached(self, *block_sizes: int) -> CachedAttention:
        """Return the layer for incremental evaluation, blockwise if block sizes are given.

        The rotary angles follow from the absolute position of the tokens in the cache, which
        therefore stores encoded keys, as the reference does.
        """
        attention = BlockwiseAttention(self.layer, *block_sizes) if block_sizes else self.layer
        return _EncodedCachedAttention(attention, self)

    def _fold(self, query: ArrayLike, *shared: ArrayLike) -> tuple[FloatArray, ...]:
        """Insert the axis of the heads per group: ``(B, g, r, T, d)`` and ``(B, g, 1, S, d)``."""
        q = np.asarray(query)
        *batch, _, length, d_k = q.shape
        groups = self.num_kv_heads
        folded = q.reshape(*batch, groups, self.num_heads // groups, length, d_k)
        return folded, *(np.asarray(a)[..., np.newaxis, :, :] for a in shared)

    def _attend(self, query, key, value, key_padding_mask):
        operands = self._fold(query, key, value)
        length = operands[0].shape[-2]
        mask = layer_mask(length, True, False, key_padding_mask, None, head_axes=2)
        return scaled_dot_product_attention_forward(*operands, mask)


@dataclass(frozen=True, eq=False)
class _EncodedCachedAttention(CachedAttention):
    """Cached evaluation that encodes the absolute positions of the new tokens."""

    encoder: PretrainedAttention

    def _project(self, x: FloatArray, cache: KVCache | SlidingKVCache):
        query, key, value = super()._project(x, cache)
        return *self.encoder.encode(query, key, start_position=cache.position), value


# Access to the reference implementation. Everything below needs PyTorch.


def load_model(card: ModelCard, *, dtype: str = "float32", **options: Any) -> tuple[Any, Any]:
    """Load ``(model, tokenizer)`` in evaluation mode with the reference attention function.

    Downloads the files on first use, only as safetensors and without executing code of the
    repository. ``options`` are passed on to ``from_pretrained``, e.g. ``local_files_only=True``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"revision": card.revision, "trust_remote_code": False, **options}
    model = AutoModelForCausalLM.from_pretrained(
        card.repository,
        dtype=getattr(torch, dtype),
        attn_implementation="eager",
        use_safetensors=True,
        **options,
    )
    return model.eval(), AutoTokenizer.from_pretrained(card.repository, **options)


def attention_modules(model: Any) -> list[Any]:
    """Return the attention modules of a supported causal language model, one per layer."""
    kind = model.config.model_type
    if kind == "gpt2":
        return [block.attn for block in model.transformer.h]
    if kind in ("llama", "qwen2"):
        return [block.self_attn for block in model.model.layers]
    raise ValueError(f"unsupported model type {kind!r}; supported: gpt2, llama, qwen2")


def adapt_attention(model: Any, layer: int) -> PretrainedAttention:
    """Copy the weights of one attention layer into a layer of this package.

    Raises ``ValueError`` for a configuration that the adapter does not reproduce.
    """
    module, config = attention_modules(model)[layer], model.config
    d_k = module.head_dim
    if abs(module.scaling - d_k**-0.5) > 1e-12:
        raise ValueError(f"unsupported score scale {module.scaling}, expected 1/sqrt({d_k})")
    if config.model_type == "gpt2":
        if module.is_cross_attention or module.reorder_and_upcast_attn:
            raise ValueError("cross-attention and reordered attention are not supported")
        # Conv1D stores (d_in, d_out), as this package does, with Q, K, V side by side.
        weight, bias = _array(module.c_attn.weight), _array(module.c_attn.bias)
        qkv = (
            LinearProjection(w.copy(), b.copy())
            for w, b in zip(np.split(weight, 3, axis=1), np.split(bias, 3))
        )
        output = LinearProjection(_array(module.c_proj.weight), _array(module.c_proj.bias))
        return PretrainedAttention(
            MultiHeadAttention(QKVProjection(*qkv), output, module.num_heads, causal=True)
        )
    rope = config.rope_parameters
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"unsupported rotary encoding {rope['rope_type']!r}")
    if getattr(module, "sliding_window", None) is not None:
        raise ValueError("layers with a sliding window are not supported")
    projections = (  # torch.nn.Linear stores (d_out, d_in)
        LinearProjection(
            _array(linear.weight).T.copy(),
            None if linear.bias is None else _array(linear.bias),
        )
        for linear in (module.q_proj, module.k_proj, module.v_proj, module.o_proj)
    )
    return PretrainedAttention(
        GroupedQueryAttention(
            *projections,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            causal=True,
        ),
        rope_theta=float(rope["rope_theta"]),
    )


@contextmanager
def record_attention(
    model: Any, layers: Iterable[int] | None = None
) -> Iterator[dict[int, AttentionTrace]]:
    """Record the attention of ``model`` in a dictionary ``{layer: AttentionTrace of tensors}``.

    The model itself computes all values. The operands and results of its attention function are
    intercepted by a wrapper around the function, the others by hooks. Only the scores, which the
    reference does not expose, are evaluated here with the expression of the reference. Within
    the context, a later call of the model replaces the values of an earlier one.

    If the model records gradients, all tensors but the unencoded projections retain them, see
    :func:`trace_gradients`.
    """
    modules = attention_modules(model)
    if model.config._attn_implementation != "eager":
        raise ValueError("load the model with attn_implementation='eager'")
    selected = set(range(len(modules)) if layers is None else layers)
    parts: dict[int, dict[str, Any]] = {index: {} for index in selected}
    traces: dict[int, AttentionTrace] = {}
    library = sys.modules[type(modules[0]).__module__]
    reference = library.eager_attention_forward

    def attention(module, query, key, value, mask, **kwargs):
        heads, weights = reference(module, query, key, value, mask, **kwargs)
        if module.layer_idx in selected:
            shared = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
            parts[module.layer_idx].update(
                encoded_query=_retain(query),
                encoded_key=_retain(key),
                value=_retain(value),
                scores=(query @ shared.transpose(-1, -2) * kwargs["scaling"]).detach(),
                weights=_retain(weights),
                heads=_retain(heads),
            )
        return heads, weights

    def finish(index):
        module = modules[index]

        def hook(_module, inputs, output):
            p = parts[index]
            if hasattr(module, "c_attn"):
                query, key, _ = p["fused"].chunk(3, dim=-1)
            else:
                query, key = p["q_proj"], p["k_proj"]
            query, key = (
                a.unflatten(-1, (-1, module.head_dim)).transpose(1, 2) for a in (query, key)
            )
            traces[index] = AttentionTrace(
                p["inputs"],
                query,
                key,
                p["value"],
                p["encoded_query"],
                p["encoded_key"],
                p["scores"],
                p["weights"],
                p["heads"],
                _retain(inputs[0]),
                _retain(output),
            )

        return hook

    def keep(index, name):
        def hook(_module, inputs, output):
            parts[index]["inputs"] = _retain(inputs[0])
            parts[index][name] = output

        return hook

    handles = []
    for index in selected:
        module = modules[index]
        if hasattr(module, "c_attn"):
            handles.append(module.c_attn.register_forward_hook(keep(index, "fused")))
        else:
            for name in ("q_proj", "k_proj"):
                handles.append(getattr(module, name).register_forward_hook(keep(index, name)))
        handles.append(_output_module(module).register_forward_hook(finish(index)))
    library.eager_attention_forward = attention
    try:
        yield traces
    finally:
        library.eager_attention_forward = reference
        for handle in handles:
            handle.remove()


def trace_arrays(trace: AttentionTrace) -> AttentionTrace:
    """Convert a recorded trace to NumPy arrays with the layout of :class:`AttentionTrace`."""
    return _head_axis_first(AttentionTrace(*(_array(tensor) for tensor in trace)))


def trace_gradients(trace: AttentionTrace) -> AttentionTrace:
    """Return the gradients of the recorded tensors after ``loss.backward()``.

    Fields without a retained gradient, i.e. ``query``, ``key`` and ``scores``, are ``None``.
    """
    return _head_axis_first(
        AttentionTrace(
            *(
                _array(tensor.grad) if tensor.retains_grad and tensor.grad is not None else None
                for tensor in trace
            )
        )
    )


@contextmanager
def heads_removed(model: Any, removed: Mapping[int, ArrayLike]) -> Iterator[None]:
    """Within the context, set the outputs of ``{layer: heads}`` to zero before ``W_O``."""
    modules = attention_modules(model)

    def remove(module, heads):
        def hook(_module, inputs):
            split = inputs[0].unflatten(-1, (-1, module.head_dim)).clone()  # (B, T, h, d_v)
            split[..., heads, :] = 0
            return (split.flatten(-2),)

        return hook

    handles = []
    try:
        for index, heads in removed.items():
            module = modules[index]
            indices = head_indices(heads, model.config.num_attention_heads).tolist()
            handles.append(
                _output_module(module).register_forward_pre_hook(remove(module, indices))
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def _output_module(module: Any) -> Any:
    return module.c_proj if hasattr(module, "c_proj") else module.o_proj


def _retain(tensor: Any) -> Any:
    if tensor.requires_grad:
        tensor.retain_grad()
    return tensor


def _array(tensor: Any) -> np.ndarray:
    return tensor.detach().cpu().numpy().copy()


def _head_axis_first(trace: AttentionTrace) -> AttentionTrace:
    """The attention function of the reference returns head outputs ``(B, T, h, d_v)``."""
    if trace.heads is None:
        return trace
    return trace._replace(heads=np.swapaxes(trace.heads, 1, 2))
