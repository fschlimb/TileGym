# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import math

import cuda.tile as ct
import torch

_LOG2_E = math.log2(math.e)
KEY_TILE_SIZE = 32


@ct.kernel
def _causal_attention(
    query,
    key,
    value,
    output,
    mask,
    HAS_MASK: ct.Constant[bool],
    SEQ: ct.Constant[int],
    GROUP: ct.Constant[int],
    TM: ct.Constant[int],
    TN: ct.Constant[int],
    DIM: ct.Constant[int],
    SCALE: ct.Constant[float],
):
    row, head = ct.bid(0), ct.bid(1)
    batch, tile = row // (SEQ // TM), row % (SEQ // TM)
    kv_head = head // GROUP
    q = ct.load(query, (row, head), (TM, DIM))
    positions = tile * TM + ct.arange(TM, dtype=ct.int32)
    key_offsets = ct.arange(TN, dtype=ct.int32)
    maximum = ct.full((TM, 1), -float("inf"), ct.float32)
    total = ct.full((TM, 1), 0.0, ct.float32)
    acc = ct.full((TM, DIM), 0.0, ct.float32)
    for step in range(ct.cdiv((tile + 1) * TM, TN)):
        key_row = batch * (SEQ // TN) + step
        k = ct.load(key, (key_row, kv_head), (TN, DIM))
        scores = ct.mma(q, ct.transpose(k, 0, 1), ct.full((TM, TN), 0.0, ct.float32)) * SCALE
        if HAS_MASK:
            bias = ct.load(mask, (tile, step), (TM, TN)).astype(ct.float32)
            scores = scores + bias * _LOG2_E
        scores = ct.where(positions[:, None] >= (step * TN + key_offsets)[None, :], scores, -float("inf"))
        next_max = ct.maximum(maximum, ct.max(scores, axis=1, keepdims=True))
        safe_max = next_max
        if HAS_MASK:
            safe_max = ct.where(next_max == -float("inf"), 0.0, next_max)
        prob = ct.exp2(scores - safe_max)
        rescale = ct.exp2(maximum - safe_max)
        total = total * rescale + ct.sum(prob, axis=1, keepdims=True)
        maximum = next_max
        v = ct.load(value, (key_row, kv_head), (TN, DIM))
        acc = ct.mma(prob.astype(query.dtype), v, acc * rescale)
    if HAS_MASK:
        total = ct.where(total == 0.0, 1.0, total)
    ct.store(output, (row, head), (acc / total).astype(output.dtype))


def causal_attention(query, key, value, sequence, mask=None, *, head_dim=128):
    """Cache-free BF16 causal GQA with an optional shared additive bias."""
    rows, query_width = query.shape
    tm, tn = 16, KEY_TILE_SIZE
    key_width = key.shape[1]
    if (
        head_dim not in (64, 128)
        or sequence <= 0
        or sequence % tn
        or rows <= 0
        or rows % sequence
        or key.shape != (rows, key_width)
        or value.shape != key.shape
        or key_width <= 0
        or key_width % head_dim
        or query_width <= 0
        or query_width % key_width
    ):
        raise ValueError("XPU causal attention requires whole groups of 64- or 128-wide heads and 32-token key tiles.")
    if not query.is_xpu or any(
        tensor.device != query.device or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
        for tensor in (query, key, value)
    ):
        raise ValueError("XPU causal attention requires contiguous BF16 tensors on the same XPU device.")
    if mask is not None and (
        mask.shape != (sequence, sequence)
        or mask.dtype != query.dtype
        or mask.device != query.device
        or not mask.is_contiguous()
    ):
        raise ValueError("XPU causal attention requires a shared contiguous BF16 mask matching the sequence.")

    output = torch.empty_like(query)
    scale = _LOG2_E / math.sqrt(head_dim)
    with ct.backend_options({"block_threads": 16, "assume_in_bounds": True}):
        ct.launch(
            torch.xpu.current_stream(query.device),
            (rows // tm, query_width // head_dim, 1),
            _causal_attention,
            (
                query,
                key,
                value,
                output,
                query if mask is None else mask,
                mask is not None,
                sequence,
                query_width // key_width,
                tm,
                tn,
                head_dim,
                scale,
            ),
        )
    return output
