# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch


@ct.kernel
def _rope_tables_kernel(
    inv_freq, cos, sin, SCALE: ct.Constant[float], ROWS: ct.Constant[int], HALF_DIM: ct.Constant[int]
):
    row = ct.bid(0)
    positions = (row * ROWS + ct.arange(ROWS, dtype=ct.int32)).astype(ct.float32)
    frequencies = ct.load(inv_freq, (0,), (HALF_DIM,)).astype(ct.float32)
    angles = positions[:, None] * frequencies[None, :]
    cos_tile = (ct.cos(angles) * SCALE).astype(cos.dtype)
    sin_tile = (ct.sin(angles) * SCALE).astype(sin.dtype)
    for half in range(2):
        ct.store(cos, (row, half), cos_tile)
        ct.store(sin, (row, half), sin_tile)


def rope_tables(inv_freq, sequence, attention_scaling):
    """Build (sequence, head_dim) BF16 cos and sin tables from Llama's configured inverse frequencies."""
    if not inv_freq.is_xpu or inv_freq.shape not in ((32,), (64,)) or sequence <= 0:
        raise ValueError("XPU RoPE tables require 32 or 64 inverse frequencies on XPU and a positive sequence length.")
    half_dim = inv_freq.numel()
    tile_rows = 16
    cos = torch.empty((sequence, 2 * half_dim), dtype=torch.bfloat16, device=inv_freq.device)
    sin = torch.empty_like(cos)
    with ct.backend_options({"block_threads": 16, "assume_in_bounds": sequence % tile_rows == 0}):
        ct.launch(
            torch.xpu.current_stream(inv_freq.device),
            (ct.cdiv(sequence, tile_rows), 1, 1),
            _rope_tables_kernel,
            (inv_freq, cos, sin, attention_scaling, tile_rows, half_dim),
        )
    return cos, sin


def _mul_bf16(lhs, rhs):
    """Match the BF16 rounding of the separate operations in Llama RoPE."""
    return (lhs * rhs).astype(ct.bfloat16).astype(ct.float32)


def _rotate_head(tensor, row, head, cos_tile, sin_tile, half_dim):
    first_index = (row, 2 * head)
    second_index = (row, 2 * head + 1)
    first = ct.load(tensor, index=first_index, shape=(1, half_dim)).astype(ct.float32)
    second = ct.load(tensor, index=second_index, shape=(1, half_dim)).astype(ct.float32)
    rotated_first = _mul_bf16(first, cos_tile) - _mul_bf16(second, sin_tile)
    rotated_second = _mul_bf16(second, cos_tile) + _mul_bf16(first, sin_tile)
    ct.store(tensor, index=first_index, tile=rotated_first.astype(tensor.dtype))
    ct.store(tensor, index=second_index, tile=rotated_second.astype(tensor.dtype))


@ct.kernel
def _rope_kernel(q, k, cos, sin, COS_ROWS: ct.Constant[int], GROUP_SIZE: ct.Constant[int], HALF_DIM: ct.Constant[int]):
    row = ct.bid(0)
    kv_head = ct.bid(1)
    cos_index = (row % COS_ROWS, 0)
    cos_tile = ct.load(cos, index=cos_index, shape=(1, HALF_DIM)).astype(ct.float32)
    sin_tile = ct.load(sin, index=cos_index, shape=(1, HALF_DIM)).astype(ct.float32)

    for group_head in range(GROUP_SIZE):
        _rotate_head(q, row, kv_head * GROUP_SIZE + group_head, cos_tile, sin_tile, HALF_DIM)
    _rotate_head(k, row, kv_head, cos_tile, sin_tile, HALF_DIM)


def rope_(query, key, cos, sin):
    """Rotate 64- or 128-wide BF16 heads in place; row r uses table row r % len(cos)."""
    rows, query_width = query.shape
    key_width = key.shape[1]
    if cos.ndim != 2 or cos.shape != sin.shape:
        raise ValueError("XPU RoPE requires matching (sequence, head_dim) tables.")
    table_rows, head_dim = cos.shape
    if not query.is_xpu or any(
        tensor.dtype != torch.bfloat16 or tensor.device != query.device or not tensor.is_contiguous()
        for tensor in (query, key, cos, sin)
    ):
        raise ValueError("XPU RoPE requires contiguous BF16 tensors on the same XPU device.")
    if (
        head_dim not in (64, 128)
        or key.shape != (rows, key_width)
        or not key_width
        or key_width % head_dim
        or not query_width
        or query_width % key_width
        or not table_rows
        or rows % table_rows
    ):
        raise ValueError("XPU RoPE requires whole groups of 64- or 128-wide heads and tables covering whole sequences.")

    if rows:
        with ct.backend_options({"block_threads": (1, 1, 16), "assume_in_bounds": True}):
            ct.launch(
                torch.xpu.current_stream(query.device),
                (rows, key_width // head_dim, 1),
                _rope_kernel,
                (query, key, cos, sin, table_rows, query_width // key_width, head_dim // 2),
            )
    return query, key
