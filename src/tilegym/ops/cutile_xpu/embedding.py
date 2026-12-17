# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch


@ct.kernel
def _embedding_kernel(
    ids,
    weight,
    output,
    SEQ: ct.Constant[int],
    PADDED_SEQ: ct.Constant[int],
    TILE: ct.Constant[int],
):
    row, col = ct.bid(0), ct.bid(1)
    position = row // PADDED_SEQ * SEQ + min(row % PADDED_SEQ, SEQ - 1)
    token = ct.load(ids, (position,), (1,)).reshape(())
    tile = ct.load(weight, (token, col), (1, TILE))
    ct.store(output, (row, col), tile)


def embedding(ids, weight, padded_sequence):
    """Lookup validated token IDs, extending each sequence for aligned attention."""
    batch, sequence = ids.shape
    width = weight.shape[1]
    tile = 256
    output = torch.empty((batch * padded_sequence, width), dtype=weight.dtype, device=weight.device)
    with ct.backend_options({"block_threads": 16, "assume_in_bounds": True}):
        ct.launch(
            torch.xpu.current_stream(weight.device),
            (output.shape[0], width // tile, 1),
            _embedding_kernel,
            (ids.flatten(), weight, output, sequence, padded_sequence, tile),
        )
    return output
