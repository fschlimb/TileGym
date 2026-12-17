# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Explicit cuTile-XPU adapters for Hugging Face Llama generation."""

import torch
import torch.nn as nn

from .rms_norm import rms_norm as _rms_norm
from .rope import rope_
from .swiglu import swiglu as _swiglu


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight, eps):
        rows = inp.reshape(-1, inp.shape[-1]).contiguous()
        return (_rms_norm(rows, weight, eps) if rows.shape[0] else torch.empty_like(rows)).view_as(inp)


def rms_norm(input, normalized_shape, weight, eps, bias=None, mode=None, offset=0.0, **kwargs):
    if bias is not None or offset != 0.0 or mode not in (None, "multi_wave_reload"):
        raise NotImplementedError("XPU RMSNorm supports only the Llama path without bias or offset.")
    return _RMSNorm.apply(input, weight, eps)


class _TileRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, mode=None):
        return rms_norm(hidden_states, None, self.weight, self.variance_epsilon, mode=mode)


def get_rms_norm_module(model="llama"):
    if model != "llama":
        raise NotImplementedError("XPU RMSNorm is implemented for Llama only.")
    return _TileRMSNorm


class _TileRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        batch, q_heads, sequence, head_dim = q.shape
        kv_heads = k.shape[1]
        if head_dim not in (64, 128) or k.shape != (batch, kv_heads, sequence, head_dim):
            raise ValueError("XPU RoPE requires matching (batch, heads, sequence, 64 or 128) query and key.")
        if cos.ndim == 2:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        if cos.shape != sin.shape or cos.shape not in ((1, sequence, head_dim), (batch, sequence, head_dim)):
            raise ValueError("RoPE cos and sin must match the input sequence and head dimension.")
        if not q.numel():
            return q, k

        rows = batch * sequence
        query = q.transpose(1, 2).contiguous().view(rows, q_heads * head_dim)
        key = k.transpose(1, 2).contiguous().view(rows, kv_heads * head_dim)
        rope_(query, key, cos.reshape(-1, head_dim).contiguous(), sin.reshape(-1, head_dim).contiguous())
        return (
            query.view(batch, sequence, q_heads, head_dim).transpose(1, 2),
            key.view(batch, sequence, kv_heads, head_dim).transpose(1, 2),
        )


def apply_rope_base(q, k, cos, sin, position_ids=None, unsqueeze_dim=1, partial_rotary_factor=1.0):
    if unsqueeze_dim != 1 or partial_rotary_factor != 1.0:
        raise NotImplementedError("XPU RoPE supports only full Llama rotation in (batch, heads, sequence, dim) layout.")
    return _TileRopeFunction.apply(q, k, cos, sin)


class _SiLUMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        return _swiglu(gate, up)


def swiglu(gate, up):
    return _SiLUMulFunction.apply(gate, up)


class _SwiGLUMLP(nn.Module):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        if config.hidden_act not in ("silu", "swish") or config.mlp_bias:
            raise ValueError("XPU SwiGLU requires SiLU activation and bias-free projections.")

    def forward(self, hidden_states):
        return self.down_proj(swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states)))


def get_swiglu_module():
    return _SwiGLUMLP
