# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch

from ..cutile.transpose import _transpose_kernel


class _XpuTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, out):
        try:
            from cuda.tile._backends import get_backend
        except ImportError as exc:
            raise RuntimeError("XPU transpose requires an XPU build of cuTile.") from exc
        if getattr(get_backend(), "name", None) != "xpu":
            raise RuntimeError('Select the cuTile XPU runtime with cuda.tile.set_backend("xpu") before transposing.')

        rows, cols = inp.shape
        block_m, block_n = 64, 16
        if out is None:
            out = torch.empty((cols, rows), device=inp.device, dtype=inp.dtype)
        elif out.shape != (cols, rows) or out.device != inp.device or out.dtype != inp.dtype or not out.is_contiguous():
            raise ValueError("Expected contiguous out with transposed shape and input dtype/device.")

        if inp.numel() != 0:
            grid = (ct.cdiv(rows, block_m), ct.cdiv(cols, block_n), 1)
            with ct.backend_options(
                {"block_threads": (1, 32, 16), "assume_in_bounds": rows % block_m == 0 and cols % block_n == 0}
            ):
                ct.launch(
                    torch.xpu.current_stream(inp.device),
                    grid,
                    _transpose_kernel,
                    (
                        inp.clone(memory_format=torch.contiguous_format)
                        if inp.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
                        else inp.contiguous(),
                        out,
                        rows,
                        cols,
                        block_m,
                        block_n,
                    ),
                )
        return out

    @staticmethod
    def backward(ctx, dy):
        return dy.t().contiguous(), None


def transpose(inp, out=None):
    return _XpuTranspose.apply(inp, out)
