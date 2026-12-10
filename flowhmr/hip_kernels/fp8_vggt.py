"""Native RDNA4 FP8 acceleration for VGGT-Omega Aggregator blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from .fp8_linear import convert_block_linears_to_fp8


def apply_fp8_vggt(model: nn.Module, device: torch.device) -> int:
    """Convert VGGT-Omega Aggregator transformer block linears to native FP8.

    Leaves patch embedding, LayerNorms, rotary ops, and CameraHead in high precision.
    """
    aggregator = getattr(model, "aggregator", None)
    if aggregator is None:
        return 0
    converted = 0
    for attr in ("frame_blocks", "global_blocks"):
        blocks = getattr(aggregator, attr, None)
        if blocks is not None:
            converted += convert_block_linears_to_fp8(blocks, device)
    if converted and device.type == "cuda":
        torch.cuda.empty_cache()
    return converted
