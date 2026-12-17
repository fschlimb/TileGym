# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Cache-free BF16 Llama forward using cuTile-XPU kernels."""

import torch

from tilegym.ops.cutile_xpu.attention import KEY_TILE_SIZE
from tilegym.ops.cutile_xpu.attention import causal_attention
from tilegym.ops.cutile_xpu.embedding import embedding
from tilegym.ops.cutile_xpu.linear import linear
from tilegym.ops.cutile_xpu.rms_norm import rms_norm
from tilegym.ops.cutile_xpu.rope import rope_
from tilegym.ops.cutile_xpu.rope import rope_tables


def _norm(hidden, module):
    return rms_norm(hidden, module.weight, module.variance_epsilon)


def _decoder_layer(hidden, layer, cos, sin, sequence, mask):
    attn = layer.self_attn
    normalized = _norm(hidden, layer.input_layernorm)
    query = linear(normalized, attn.q_proj.weight)
    key = linear(normalized, attn.k_proj.weight)
    value = linear(normalized, attn.v_proj.weight)
    rope_(query, key, cos, sin)
    output = causal_attention(query, key, value, sequence, mask, head_dim=cos.shape[-1])
    hidden = linear(output, attn.o_proj.weight, residual=hidden)

    normalized = _norm(hidden, layer.post_attention_layernorm)
    mlp = layer.mlp
    gate = linear(normalized, mlp.gate_proj.weight, silu=True)
    gated = linear(normalized, mlp.up_proj.weight, multiply=gate)
    return linear(gated, mlp.down_proj.weight, residual=hidden)


def _prepare_input_ids(input_ids, vocab_size, device):
    if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("XPU prefill requires a nonempty 2D integer token tensor.")
    ids = input_ids.to(copy=True, memory_format=torch.contiguous_format)
    max_token = min(vocab_size - 1, torch.iinfo(torch.int32).max)
    if ids.min().item() < 0 or ids.max().item() > max_token:
        raise ValueError("Input tokens must be valid embedding indices.")
    return ids.to(device=device, dtype=torch.int32)


def _padded_sequence_length(sequence):
    """Preserve the aligned prefill schedule without padding short sequences all the way to 128."""
    if sequence <= KEY_TILE_SIZE:
        return KEY_TILE_SIZE
    alignment = 64 if sequence <= 64 else 128
    return (sequence + alignment - 1) // alignment * alignment


def _prepare_attention_mask(attention_mask, sequence, padded_sequence, device, dtype):
    if attention_mask.shape != (1, 1, sequence, sequence) or attention_mask.dtype != dtype:
        raise ValueError("XPU prefill expects a shared BF16 additive mask of shape (1, 1, sequence, sequence).")
    mask = attention_mask[0, 0]
    positions = torch.arange(sequence, device=mask.device)
    invalid = torch.zeros((), dtype=torch.bool, device=mask.device)
    for start in range(0, sequence, 128):
        stop = start + 128
        future = positions[start:stop, None] < positions[None, :]
        invalid.logical_or_((~mask[start:stop].isneginf() & future).any())
    if invalid.item():
        raise ValueError("XPU prefill applies causality itself; the mask must be -inf above the diagonal.")
    mask = mask.to(device=device)
    pad = padded_sequence - sequence
    return torch.nn.functional.pad(mask, (0, pad, 0, pad)) if pad else mask.contiguous()


class LlamaPrefill:
    """Prepared, resident-input forward for a fixed batch of unpadded token IDs."""

    def __init__(self, model, input_ids, logits_to_keep=0, *, attention_mask=None):
        config = model.config
        weight = model.model.embed_tokens.weight
        if (
            config.model_type != "llama"
            or config.head_dim not in (64, 128)
            or config.hidden_size % 1024
            or config.intermediate_size % 64
            or config.vocab_size % 64
            or config.attention_bias
            or config.mlp_bias
            or config.hidden_act not in ("silu", "swish")
            or config.rope_parameters["rope_type"] not in ("default", "llama3")
        ):
            raise ValueError("XPU prefill requires aligned, bias-free Llama with full 64- or 128-wide RoPE and SiLU.")
        if not weight.is_xpu or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("XPU prefill requires a contiguous BF16 Llama checkpoint on XPU.")

        self._ids = _prepare_input_ids(input_ids, weight.shape[0], weight.device)
        self.batch, self.sequence = self._ids.shape
        if self.sequence > config.max_position_embeddings or not 0 <= logits_to_keep <= self.sequence:
            raise ValueError("Input length or logits_to_keep is outside the supported sequence range.")
        self.model = model
        self.logit_rows = logits_to_keep or self.sequence
        self.padded_sequence = _padded_sequence_length(self.sequence)
        rotary = model.model.rotary_emb
        if rotary.inv_freq.shape != (config.head_dim // 2,):
            raise ValueError("XPU prefill requires RoPE inverse frequencies matching the full head dimension.")
        self.inv_freq = rotary.inv_freq.to(device=weight.device).contiguous()
        self.rope_scale = rotary.attention_scaling
        self.mask = None
        if attention_mask is not None:
            self.mask = _prepare_attention_mask(
                attention_mask, self.sequence, self.padded_sequence, weight.device, weight.dtype
            )

    @torch.inference_mode()
    def __call__(self):
        decoder = self.model.model
        hidden = embedding(self._ids, decoder.embed_tokens.weight, self.padded_sequence)
        cos, sin = rope_tables(self.inv_freq, self.padded_sequence, self.rope_scale)
        for layer in decoder.layers:
            hidden = _decoder_layer(hidden, layer, cos, sin, self.padded_sequence, self.mask)
        norm = decoder.norm
        hidden = rms_norm(
            hidden,
            norm.weight,
            norm.variance_epsilon,
            segment=self.padded_sequence,
            start=self.sequence - self.logit_rows,
            count=self.logit_rows,
        )
        return linear(hidden, self.model.lm_head.weight).view(self.batch, self.logit_rows, -1)
