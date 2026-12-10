"""Reusable RDNA4 native OCP FP8 (e4m3fn) Linear wrapper for VGGT-Omega and HaMeR."""

from __future__ import annotations

import torch
import torch.nn as nn

from .kernels import launch_absmax_fp16, launch_quant_fp16_to_fp8


FP8_MAX = 448.0


def quantize_linear_weight_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize (out, in) weight into column-major FP8 e4m3fn with safe mean scaling."""
    w = weight.detach().float()
    sw = w.abs().amax(dim=1).clamp(min=1e-12) / FP8_MAX
    sw_mean = sw.mean().clamp(min=1e-12)
    sw_ratio = (sw / sw_mean).to(torch.float16).contiguous()
    wq_t = (w / sw[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).t()
    return wq_t, sw_mean.to(torch.float32), sw_ratio


class FP8Linear(nn.Module):
    """Drop-in nn.Linear replacement using native torch._scaled_mm on gfx120x."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        wq_t, sw_mean, sw_ratio = quantize_linear_weight_fp8(linear.weight)
        self.register_buffer("weight_q_t", wq_t)
        self.register_buffer("sw_mean", sw_mean)
        self.register_buffer("sw_ratio", sw_ratio)
        bias = getattr(linear, "bias", None)
        self.register_buffer(
            "bias_fp16",
            bias.detach().to(torch.float16).contiguous() if bias is not None else None,
        )
        self.register_buffer("_absmax_u32", torch.zeros((1,), dtype=torch.int32), persistent=False)
        self.register_buffer("_scale_buf", torch.empty((1,), dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        k = self.in_features
        x2 = x.reshape(-1, k)
        m = x2.shape[0]
        if m == 0:
            return x.new_empty(*orig_shape[:-1], self.out_features)
        if x2.dtype != torch.float16 or not x2.is_contiguous():
            x2 = x2.to(torch.float16).contiguous()

        x_fp8 = torch.empty((m, k), device=x2.device, dtype=torch.float8_e4m3fn)
        launch_absmax_fp16(x2, self._absmax_u32)
        launch_quant_fp16_to_fp8(x2, x_fp8, self._absmax_u32, self._scale_buf)

        out = torch._scaled_mm(
            x_fp8,
            self.weight_q_t,
            scale_a=self._scale_buf,
            scale_b=self.sw_mean,
            out_dtype=torch.float16,
            use_fast_accum=True,
        )
        out.mul_(self.sw_ratio)
        if self.bias_fp16 is not None:
            out.add_(self.bias_fp16)

        if orig_dtype != torch.float16:
            out = out.to(orig_dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)


def convert_block_linears_to_fp8(
    module: nn.Module,
    device: torch.device,
    *,
    min_params: int = 16384,
) -> int:
    """Recursively replace eligible nn.Linear layers inside ``module`` with FP8Linear."""
    converted = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            if (
                child.in_features % 16 == 0
                and child.out_features % 16 == 0
                and child.in_features * child.out_features >= min_params
            ):
                setattr(module, name, FP8Linear(child).to(device))
                converted += 1
        elif not isinstance(child, FP8Linear):
            converted += convert_block_linears_to_fp8(child, device, min_params=min_params)
    return converted
