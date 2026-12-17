# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch


def _sigmoid(value):
    return 1.0 / (1.0 + ct.exp(-value))


def _silu(value):
    return value * _sigmoid(value)


@ct.kernel
def _swiglu_forward_kernel(gate, up, out, TILE_N: ct.Constant[int]):
    index = (ct.bid(0), ct.bid(1))
    gate_tile = ct.load(gate, index=index, shape=(1, TILE_N)).astype(ct.float32)
    up_tile = ct.load(up, index=index, shape=(1, TILE_N))
    out_tile = _silu(gate_tile).astype(gate.dtype) * up_tile
    ct.store(out, index=index, tile=out_tile)


def swiglu(gate, up):
    if (
        not gate.is_xpu
        or gate.dtype != torch.bfloat16
        or up.dtype != gate.dtype
        or up.device != gate.device
        or up.shape != gate.shape
    ):
        raise ValueError("XPU SwiGLU requires matching BF16 inputs on the same XPU device.")

    shape = gate.shape
    cols = shape[-1]
    tile_n = 512
    if cols == 0:
        raise ValueError("XPU SwiGLU requires a positive intermediate size.")
    if cols % tile_n:
        return torch.nn.functional.silu(gate) * up

    gate = gate.reshape(-1, cols).contiguous()
    up = up.reshape(-1, cols).contiguous()
    out = torch.empty_like(gate)
    if gate.shape[0]:
        grid = (gate.shape[0], cols // tile_n, 1)
        with ct.backend_options({"block_threads": (1, 32, 16), "assume_in_bounds": True}):
            ct.launch(torch.xpu.current_stream(gate.device), grid, _swiglu_forward_kernel, (gate, up, out, tile_n))
    return out.view(shape)
