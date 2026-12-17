# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch


@ct.kernel
def _rms_norm_kernel(
    x,
    weight,
    out,
    segment_tiles,
    start_tile,
    count_tiles,
    N: ct.Constant[int],
    EPS: ct.Constant[float],
    TILE_M: ct.Constant[int],
    TILE_N: ct.Constant[int],
):
    tile = ct.bid(0)
    row = tile // count_tiles * segment_tiles + start_tile + tile % count_tiles
    squares = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)
    for col in range(N // TILE_N):
        values = ct.load(x, index=(row, col), shape=(TILE_M, TILE_N)).astype(ct.float32)
        squares += values * values

    rstd = ct.rsqrt(ct.sum(squares, axis=1, keepdims=True) / N + EPS)
    for col in range(N // TILE_N):
        values = ct.load(x, index=(row, col), shape=(TILE_M, TILE_N)).astype(ct.float32)
        scale = ct.load(weight, index=(0, col), shape=(1, TILE_N)).astype(ct.float32)
        normalized = (values * rstd).astype(x.dtype).astype(ct.float32)
        ct.store(out, index=(tile, col), tile=(normalized * scale).astype(x.dtype))


def rms_norm(x, weight, eps, *, segment=None, start=0, count=None):
    """BF16 RMSNorm of rows [start, start + count) in every `segment`-row block of 2D `x`."""
    rows, cols = x.shape
    segment = rows if segment is None else segment
    count = segment - start if count is None else count
    if not x.is_xpu or any(
        tensor.dtype != torch.bfloat16 or tensor.device != x.device or not tensor.is_contiguous()
        for tensor in (x, weight)
    ):
        raise ValueError("XPU RMSNorm requires contiguous BF16 input and weight on the same XPU device.")
    if not cols or cols % 1024 or weight.shape != (cols,):
        raise ValueError("XPU RMSNorm requires a matching weight and hidden size divisible by 1024.")
    if segment <= 0 or rows % segment or start < 0 or count <= 0 or start + count > segment:
        raise ValueError("XPU RMSNorm requires a nonempty row range inside whole segments.")

    tile_m, tile_n, threads = (1, 1024, (1, 32, 16))
    if segment % 64 == 0 and start % 64 == 0 and count % 64 == 0:
        tile_m, tile_n, threads = 64, 32, 128
    out = torch.empty((rows // segment * count, cols), dtype=x.dtype, device=x.device)
    with ct.backend_options({"block_threads": threads, "assume_in_bounds": True}):
        ct.launch(
            torch.xpu.current_stream(x.device),
            (out.shape[0] // tile_m, 1, 1),
            _rms_norm_kernel,
            (
                x,
                weight.view(1, cols),
                out,
                segment // tile_m,
                start // tile_m,
                count // tile_m,
                cols,
                eps,
                tile_m,
                tile_n,
            ),
        )
    return out
