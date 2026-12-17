# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch

from .swiglu import _silu

_NONE, _ADD, _MULTIPLY, _SILU = range(4)


# Adapted from Lighthouse's M=2048 entries in lighthouse/schedule/xegpu/matmul_params.json.
_PROJECTION_8B_2048 = {
    # (N, K): (A load, A prefetch, native B prefetch, A/B distances)
    (4096, 4096): ((32, 32), (16, 16), (32, 16), (1, 1)),
    (1024, 4096): ((16, 32), (8, 32), (16, 16), (1, 1)),
    (14336, 4096): ((16, 16), (16, 16), (16, 32), (1, 1)),
    (4096, 14336): ((8, 32), (8, 32), (16, 16), (1, 2)),
    (128256, 4096): ((8, 32), (16, 16), (16, 16), (2, 1)),
}


@ct.kernel
def _linear_kernel(
    inputs,
    weight,
    output,
    epilogue_input,
    EPILOGUE: ct.Constant[int],
    K: ct.Constant[int],
    TM: ct.Constant[int],
    TN: ct.Constant[int],
    TK: ct.Constant[int],
):
    row, col = ct.bid(0), ct.bid(1)
    acc = ct.full((TM, TN), 0, dtype=ct.float32)
    for step in range(K // TK):
        lhs = ct.load(inputs, (row, step), (TM, TK), padding_mode=ct.PaddingMode.ZERO)
        rhs = ct.load(weight, (col, step), (TN, TK))
        acc = ct.mma(lhs, ct.transpose(rhs, 0, 1), acc)

    rounded = acc.astype(output.dtype)
    if EPILOGUE == _SILU:
        rounded = _silu(rounded.astype(ct.float32)).astype(output.dtype)
    elif EPILOGUE == _ADD or EPILOGUE == _MULTIPLY:
        other = ct.load(epilogue_input, (row, col), (TM, TN), padding_mode=ct.PaddingMode.ZERO)
        if EPILOGUE == _ADD:
            rounded = (rounded.astype(ct.float32) + other.astype(ct.float32)).astype(output.dtype)
        else:
            rounded = (rounded.astype(ct.float32) * other.astype(ct.float32)).astype(output.dtype)
    ct.store(output, (row, col), rounded)


def linear(inputs, weight, residual=None, *, silu=False, multiply=None):
    """Bias-free BF16 XPU projection using native [out, in] weights."""
    rows, depth = inputs.shape
    cols, weight_depth = weight.shape
    if rows <= 0 or depth <= 0 or cols <= 0 or depth != weight_depth or depth % 32 or cols % 64:
        raise ValueError("XPU linear requires positive extents, matching K divisible by 32 and N divisible by 64.")
    if not inputs.is_xpu or any(
        tensor.device != inputs.device or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
        for tensor in (inputs, weight)
    ):
        raise ValueError("XPU linear requires contiguous BF16 inputs and weights on the same XPU device.")
    if (residual is not None) + (multiply is not None) + silu > 1:
        raise ValueError("XPU linear accepts one of residual, multiply or SiLU.")
    operand = residual if residual is not None else multiply
    if operand is not None and (
        operand.shape != (rows, cols)
        or operand.device != inputs.device
        or operand.dtype != inputs.dtype
        or not operand.is_contiguous()
    ):
        raise ValueError("XPU linear requires a contiguous epilogue operand matching the output.")
    epilogue = _ADD if residual is not None else _MULTIPLY if multiply is not None else _SILU if silu else _NONE

    tk = 32
    options = {}
    if rows >= 2048 and rows % 256 == 0 and cols % 256 == 0:
        tm, tn, threads = 256, 256, 512
        layout = {"subgroup_tile": (32, 64)}
        options["xegpu_layout"] = layout
        projection = _PROJECTION_8B_2048.get((cols, depth)) if rows == 2048 else None
        if projection is not None:
            lhs_load, lhs_prefetch, rhs_prefetch, distances = projection
            layout["load_tiles"] = {0: lhs_load}
            layout["prefetch_tiles"] = {0: lhs_prefetch, 1: rhs_prefetch}
            options["prefetch"] = dict(enumerate(distances))
    elif rows < 128 or cols % 128:
        tm, tn, threads = 32, 64, 32
    else:
        tm, tn, threads = 128, 128, 128
    output = torch.empty((rows, cols), dtype=inputs.dtype, device=inputs.device)
    with ct.backend_options({"block_threads": threads, "assume_in_bounds": rows % tm == 0, **options}):
        ct.launch(
            torch.xpu.current_stream(inputs.device),
            (ct.cdiv(rows, tm), cols // tn, 1),
            _linear_kernel,
            (inputs, weight, output, output if operand is None else operand, epilogue, depth, tm, tn, tk),
        )
    return output
