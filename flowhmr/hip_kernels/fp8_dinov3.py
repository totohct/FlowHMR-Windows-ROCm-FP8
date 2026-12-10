"""Native RDNA4 FP8 + pure HIP accelerated DINOv3 ViT backbone for SAM 3D Body."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    launch_flash_attn_wmma_f16_d64_absmax,
    launch_fused_attn_out_transpose_absmax,
    launch_fused_attn_out_transpose_fp8_delayed,
    launch_fused_qkv_rope_fp16,
    launch_fused_residual_ls_layernorm_absmax,
    launch_fused_residual_ls_layernorm_fp8_delayed,
    launch_fused_residual_ls_only,
    launch_fused_swiglu_absmax,
    launch_fused_swiglu_fp8_delayed,
    launch_layernorm_fp16_absmax,
    launch_layernorm_fp8_delayed,
    launch_quant_fp16_to_fp8,
    launch_update_delayed_scales_and_zero,
)
from .runtime import _parse_bool_env, current_hip_arch


FP8_MAX = 448.0


def _quantize_linear_weight(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize (N, K) weight to column-major FP8 e4m3fn with overflow-safe per-channel scaling."""
    w = weight.detach().float()
    sw = w.abs().amax(dim=1).clamp(min=1e-12) / FP8_MAX
    sw_mean = sw.mean().clamp(min=1e-12)
    sw_ratio = (sw / sw_mean).to(torch.float16).contiguous()
    wq_t = (w / sw[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).t()
    return wq_t, sw_mean.to(torch.float32), sw_ratio


def _extract_bias(linear: nn.Module) -> Optional[torch.Tensor]:
    bias = getattr(linear, "bias", None)
    if bias is None:
        return None
    b = bias.detach().float()
    mask = getattr(linear, "bias_mask", None)
    if mask is not None:
        b = b * mask.detach().float()
    return b.to(torch.float16).contiguous()


class _FP8DINOBlock(nn.Module):
    """Quantized DINOv3 SelfAttentionBlock weights stored as contiguous FP8 + FP16 buffers."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.num_heads = int(block.attn.num_heads)
        self.head_dim = int(block.norm1.normalized_shape[0]) // self.num_heads
        self.norm1_eps = float(block.norm1.eps)
        self.norm2_eps = float(block.norm2.eps)

        self.register_buffer("norm1_w", block.norm1.weight.detach().to(torch.float16).contiguous())
        self.register_buffer(
            "norm1_b",
            block.norm1.bias.detach().to(torch.float16).contiguous() if block.norm1.bias is not None else None,
        )
        self.register_buffer("norm2_w", block.norm2.weight.detach().to(torch.float16).contiguous())
        self.register_buffer(
            "norm2_b",
            block.norm2.bias.detach().to(torch.float16).contiguous() if block.norm2.bias is not None else None,
        )

        ls1 = getattr(block.ls1, "gamma", None)
        ls2 = getattr(block.ls2, "gamma", None)
        self.register_buffer("ls1_gamma", ls1.detach().to(torch.float16).contiguous() if ls1 is not None else None)
        self.register_buffer("ls2_gamma", ls2.detach().to(torch.float16).contiguous() if ls2 is not None else None)

        # QKV
        qkv_wq_t, qkv_sw_mean, qkv_sw_ratio = _quantize_linear_weight(block.attn.qkv.weight)
        self.register_buffer("qkv_w_t", qkv_wq_t)
        self.register_buffer("qkv_sw_mean", qkv_sw_mean)
        self.register_buffer("qkv_sw_ratio", qkv_sw_ratio)
        self.register_buffer("qkv_bias", _extract_bias(block.attn.qkv))

        # Attn Proj
        proj_wq_t, proj_sw_mean, proj_sw_ratio = _quantize_linear_weight(block.attn.proj.weight)
        self.register_buffer("proj_w_t", proj_wq_t)
        self.register_buffer("proj_sw_mean", proj_sw_mean)
        self.register_buffer("proj_sw_ratio", proj_sw_ratio)
        self.register_buffer("proj_bias", _extract_bias(block.attn.proj))

        # SwiGLU: fuse w1 + w2 into (2*H_ffn, C)
        w12_weight = torch.cat((block.mlp.w1.weight.detach(), block.mlp.w2.weight.detach()), dim=0)
        w12_wq_t, w12_sw_mean, w12_sw_ratio = _quantize_linear_weight(w12_weight)
        self.register_buffer("w12_w_t", w12_wq_t)
        self.register_buffer("w12_sw_mean", w12_sw_mean)
        self.register_buffer("w12_sw_ratio", w12_sw_ratio)
        b1 = _extract_bias(block.mlp.w1)
        b2 = _extract_bias(block.mlp.w2)
        if b1 is not None and b2 is not None:
            w12_bias = torch.cat((b1, b2), dim=0)
        else:
            w12_bias = None
        self.register_buffer("w12_bias", w12_bias)

        # SwiGLU down proj w3
        w3_wq_t, w3_sw_mean, w3_sw_ratio = _quantize_linear_weight(block.mlp.w3.weight)
        self.register_buffer("w3_w_t", w3_wq_t)
        self.register_buffer("w3_sw_mean", w3_sw_mean)
        self.register_buffer("w3_sw_ratio", w3_sw_ratio)
        self.register_buffer("w3_bias", _extract_bias(block.mlp.w3))
        self.ffn_hidden = int(block.mlp.w1.out_features)


class FastFP8Dinov3Encoder(nn.Module):
    """Drop-in replacement for DINOv3 DinoVisionTransformer using FP8 + fused HIP kernels."""

    def __init__(self, orig_encoder: nn.Module):
        super().__init__()
        self.patch_size = int(orig_encoder.patch_size)
        self.embed_dim = self.num_features = int(orig_encoder.embed_dim)
        self.n_blocks = int(orig_encoder.n_blocks)
        self.num_heads = int(orig_encoder.num_heads)
        self.n_storage_tokens = int(orig_encoder.n_storage_tokens)
        self.untie_cls_and_patch_norms = bool(getattr(orig_encoder, "untie_cls_and_patch_norms", False))

        self.patch_embed = orig_encoder.patch_embed.to(torch.float16)
        self.cls_token = nn.Parameter(orig_encoder.cls_token.detach().to(torch.float16), requires_grad=False)
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(
                orig_encoder.storage_tokens.detach().to(torch.float16), requires_grad=False
            )
        else:
            self.storage_tokens = None
        if hasattr(orig_encoder, "mask_token"):
            self.mask_token = nn.Parameter(
                orig_encoder.mask_token.detach().to(torch.float16), requires_grad=False
            )
        self.rope_embed = orig_encoder.rope_embed
        self.norm = orig_encoder.norm.to(torch.float16)
        self.cls_norm = orig_encoder.cls_norm.to(torch.float16) if getattr(orig_encoder, "cls_norm", None) is not None else None

        self.fp8_blocks = nn.ModuleList([_FP8DINOBlock(blk) for blk in orig_encoder.blocks])
        self._rope_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._scratch: dict[tuple[int, int, str], dict] = {}
        self._graphs: dict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._graph_failed_keys: set[tuple] = set()

    def _get_rope(self, H: int, W: int, device: torch.device) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if self.rope_embed is None:
            return None
        key = (H, W, str(device))
        cached = self._rope_cache.get(key)
        if cached is None:
            sin, cos = self.rope_embed(H=H, W=W)
            cached = (
                sin.to(device=device, dtype=torch.float16).contiguous(),
                cos.to(device=device, dtype=torch.float16).contiguous(),
            )
            self._rope_cache[key] = cached
        return cached

    def _get_scratch(self, B: int, N: int, device: torch.device) -> dict:
        key = (B, N, str(device))
        buf = self._scratch.get(key)
        if buf is None:
            C = self.embed_dim
            H = self.num_heads
            D = C // H
            M = B * N
            ffn_h = self.fp8_blocks[0].ffn_hidden
            n_sites = 4 * self.n_blocks
            # Keep only active shape buffers bounded so memory never grows unbounded across shapes
            if len(self._scratch) >= 4:
                self._scratch.clear()
                self._graphs.clear()
            mm_big = torch.empty((M * max(3 * C, 2 * ffn_h),), device=device, dtype=torch.float16)
            absmax_pp = torch.zeros((2,), device=device, dtype=torch.int32)
            absmax_sites = torch.zeros((n_sites,), device=device, dtype=torch.int32)
            scale_sites = torch.empty((n_sites,), device=device, dtype=torch.float32)
            buf = {
                "x_norm": torch.empty((M, C), device=device, dtype=torch.float16),
                "x_fp8": torch.empty((M, C), device=device, dtype=torch.float8_e4m3fn),
                "attn_flat": torch.empty((M, C), device=device, dtype=torch.float16),
                "q": torch.empty((B, H, N, D), device=device, dtype=torch.float16),
                "k": torch.empty((B, H, N, D), device=device, dtype=torch.float16),
                "v": torch.empty((B, H, N, D), device=device, dtype=torch.float16),
                "mlp_mid": torch.empty((M, ffn_h), device=device, dtype=torch.float16),
                "mlp_fp8": torch.empty((M, ffn_h), device=device, dtype=torch.float8_e4m3fn),
                "qkv_raw": mm_big[: M * 3 * C].view(M, 3 * C),
                "w12_raw": mm_big[: M * 2 * ffn_h].view(M, 2 * ffn_h),
                "c_raw": torch.empty((M, C), device=device, dtype=torch.float16),
                "absmax_pp": absmax_pp,
                "pp_views": (absmax_pp[0:1], absmax_pp[1:2]),
                "scale_buf": torch.empty((1,), device=device, dtype=torch.float32),
                "absmax_sites": absmax_sites,
                "scale_sites": scale_sites,
                "absmax_views": [absmax_sites[s : s + 1] for s in range(n_sites)],
                "scale_views": [scale_sites[s : s + 1] for s in range(n_sites)],
                "n_sites": n_sites,
                "delayed_ready": False,
            }
            self._scratch[key] = buf
        return buf

    def _prepare_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)
        parts = [self.cls_token.expand(B, -1, -1)]
        if self.storage_tokens is not None:
            parts.append(self.storage_tokens.expand(B, -1, -1))
        parts.append(x)
        return torch.cat(parts, dim=1).contiguous(), (H, W)

    def _forward_eager_impl(
        self,
        x: torch.Tensor,
        *,
        reshape: bool,
        norm: bool,
        use_delayed: bool,
    ) -> torch.Tensor:
        B, _, img_h, img_w = x.shape
        tokens, (H, W) = self._prepare_tokens(x)
        N = tokens.shape[1]
        C = self.embed_dim
        M = B * N
        prefix = 1 + self.n_storage_tokens
        rope = self._get_rope(H, W, tokens.device)
        sin_t, cos_t = rope if rope is not None else (None, None)

        sc = self._get_scratch(B, N, tokens.device)
        x_flat = tokens.view(M, C)
        x_norm = sc["x_norm"]
        x_fp8 = sc["x_fp8"]
        attn_flat = sc["attn_flat"]
        q, k, v = sc["q"], sc["k"], sc["v"]
        mlp_mid = sc["mlp_mid"]
        mlp_fp8 = sc["mlp_fp8"]
        qkv_raw = sc["qkv_raw"]
        w12_raw = sc["w12_raw"]
        c_raw = sc["c_raw"]

        blocks = self.fp8_blocks
        n_blocks = len(blocks)
        use_flash_wmma = (
            _parse_bool_env("FLOWHMR_FLASH_ATTN", True)
            and n_blocks > 0
            and blocks[0].head_dim == 64
            and current_hip_arch(tokens.device).startswith("gfx120")
        )

        if use_delayed and sc["delayed_ready"]:
            absmax_v = sc["absmax_views"]
            scale_v = sc["scale_views"]
            launch_update_delayed_scales_and_zero(
                sc["absmax_sites"], sc["scale_sites"], sc["n_sites"]
            )
            b0 = blocks[0]
            launch_layernorm_fp8_delayed(
                x_flat, b0.norm1_w, b0.norm1_b, x_fp8, absmax_v[0], scale_v[0], b0.norm1_eps
            )
            for i in range(n_blocks):
                blk = blocks[i]
                s_in = 4 * i
                s_attn = s_in + 1
                s_ln2 = s_in + 2
                s_mlp = s_in + 3

                torch._scaled_mm(
                    x_fp8, blk.qkv_w_t,
                    scale_a=scale_v[s_in], scale_b=blk.qkv_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=qkv_raw,
                )
                launch_fused_qkv_rope_fp16(
                    qkv_raw, blk.qkv_sw_ratio, blk.qkv_bias,
                    sin_t, cos_t, q, k, v,
                    B, N, blk.num_heads, blk.head_dim, prefix,
                )

                attn_out = F.scaled_dot_product_attention(q, k, v)
                launch_fused_attn_out_transpose_fp8_delayed(
                    attn_out, x_fp8, absmax_v[s_attn], scale_v[s_attn]
                )

                torch._scaled_mm(
                    x_fp8, blk.proj_w_t,
                    scale_a=scale_v[s_attn], scale_b=blk.proj_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=c_raw,
                )
                launch_fused_residual_ls_layernorm_fp8_delayed(
                    x_flat, c_raw, blk.proj_sw_ratio, blk.proj_bias, blk.ls1_gamma,
                    blk.norm2_w, blk.norm2_b, x_fp8, absmax_v[s_ln2], scale_v[s_ln2], blk.norm2_eps,
                )

                torch._scaled_mm(
                    x_fp8, blk.w12_w_t,
                    scale_a=scale_v[s_ln2], scale_b=blk.w12_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=w12_raw,
                )
                launch_fused_swiglu_fp8_delayed(
                    w12_raw, blk.w12_sw_ratio, blk.w12_bias, mlp_fp8, absmax_v[s_mlp], scale_v[s_mlp]
                )

                torch._scaled_mm(
                    mlp_fp8, blk.w3_w_t,
                    scale_a=scale_v[s_mlp], scale_b=blk.w3_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=c_raw,
                )
                if i + 1 < n_blocks:
                    nxt = blocks[i + 1]
                    s_nxt = s_in + 4
                    launch_fused_residual_ls_layernorm_fp8_delayed(
                        x_flat, c_raw, blk.w3_sw_ratio, blk.w3_bias, blk.ls2_gamma,
                        nxt.norm1_w, nxt.norm1_b, x_fp8, absmax_v[s_nxt], scale_v[s_nxt], nxt.norm1_eps,
                    )
                else:
                    launch_fused_residual_ls_only(
                        x_flat, c_raw, blk.w3_sw_ratio, blk.w3_bias, blk.ls2_gamma,
                    )
        else:
            # Dynamic 2-pass quantization (also seeds absmax_sites for delayed mode on first call)
            seed_sites = use_delayed
            if seed_sites:
                sc["absmax_sites"].zero_()
                absmax_v = sc["absmax_views"]
                scale_v = sc["scale_views"]
                def _amx(site_idx: int):
                    return absmax_v[site_idx], None, scale_v[site_idx]
            else:
                pp0, pp1 = sc["pp_views"]
                scale_buf = sc["scale_buf"]
                def _amx(site_idx: int):
                    if (site_idx & 1) == 0:
                        return pp0, pp1, scale_buf
                    return pp1, pp0, scale_buf

            b0 = blocks[0]
            a_cur, a_nxt, s_cur = _amx(0)
            launch_layernorm_fp16_absmax(
                x_flat, b0.norm1_w, b0.norm1_b, x_norm, a_cur, b0.norm1_eps, zero_absmax=False
            )
            launch_quant_fp16_to_fp8(x_norm, x_fp8, a_cur, s_cur, a_nxt)

            for i in range(n_blocks):
                blk = blocks[i]
                s_in = 4 * i
                s_attn = s_in + 1
                s_ln2 = s_in + 2
                s_mlp = s_in + 3

                _, _, s_qkv = _amx(s_in)
                torch._scaled_mm(
                    x_fp8, blk.qkv_w_t,
                    scale_a=s_qkv, scale_b=blk.qkv_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=qkv_raw,
                )
                launch_fused_qkv_rope_fp16(
                    qkv_raw, blk.qkv_sw_ratio, blk.qkv_bias,
                    sin_t, cos_t, q, k, v,
                    B, N, blk.num_heads, blk.head_dim, prefix,
                )

                if use_flash_wmma:
                    a_cur, a_nxt, s_cur = _amx(s_attn)
                    launch_flash_attn_wmma_f16_d64_absmax(
                        q, k, v, attn_flat, a_cur, zero_absmax=False
                    )
                    launch_quant_fp16_to_fp8(attn_flat, x_fp8, a_cur, s_cur, a_nxt)
                else:
                    attn_out = F.scaled_dot_product_attention(q, k, v)
                    a_cur, a_nxt, s_cur = _amx(s_attn)
                    launch_fused_attn_out_transpose_absmax(
                        attn_out, attn_flat, a_cur, zero_absmax=False
                    )
                    launch_quant_fp16_to_fp8(attn_flat, x_fp8, a_cur, s_cur, a_nxt)

                torch._scaled_mm(
                    x_fp8, blk.proj_w_t,
                    scale_a=s_cur, scale_b=blk.proj_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=c_raw,
                )
                a_cur, a_nxt, s_cur = _amx(s_ln2)
                launch_fused_residual_ls_layernorm_absmax(
                    x_flat, c_raw, blk.proj_sw_ratio, blk.proj_bias, blk.ls1_gamma,
                    blk.norm2_w, blk.norm2_b, x_norm, a_cur, blk.norm2_eps, zero_absmax=False,
                )
                launch_quant_fp16_to_fp8(x_norm, x_fp8, a_cur, s_cur, a_nxt)

                torch._scaled_mm(
                    x_fp8, blk.w12_w_t,
                    scale_a=s_cur, scale_b=blk.w12_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=w12_raw,
                )
                a_cur, a_nxt, s_cur = _amx(s_mlp)
                launch_fused_swiglu_absmax(
                    w12_raw, blk.w12_sw_ratio, blk.w12_bias, mlp_mid, a_cur, zero_absmax=False
                )
                launch_quant_fp16_to_fp8(mlp_mid, mlp_fp8, a_cur, s_cur, a_nxt)

                torch._scaled_mm(
                    mlp_fp8, blk.w3_w_t,
                    scale_a=s_cur, scale_b=blk.w3_sw_mean,
                    out_dtype=torch.float16, use_fast_accum=True, out=c_raw,
                )
                if i + 1 < n_blocks:
                    nxt = blocks[i + 1]
                    a_cur, a_nxt, s_cur = _amx(s_in + 4)
                    launch_fused_residual_ls_layernorm_absmax(
                        x_flat, c_raw, blk.w3_sw_ratio, blk.w3_bias, blk.ls2_gamma,
                        nxt.norm1_w, nxt.norm1_b, x_norm, a_cur, nxt.norm1_eps, zero_absmax=False,
                    )
                    launch_quant_fp16_to_fp8(x_norm, x_fp8, a_cur, s_cur, a_nxt)
                else:
                    launch_fused_residual_ls_only(
                        x_flat, c_raw, blk.w3_sw_ratio, blk.w3_bias, blk.ls2_gamma,
                    )

            if seed_sites:
                sc["delayed_ready"] = True

        out = tokens
        if norm:
            if self.untie_cls_and_patch_norms and self.cls_norm is not None:
                out = self.norm(out[:, prefix:])
            else:
                out = self.norm(out)[:, prefix:]
        else:
            out = out[:, prefix:]

        if reshape:
            out = out.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return out

    @torch.no_grad()
    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        *,
        n: int = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ):
        if n != 1 or return_class_token or return_extra_tokens:
            raise NotImplementedError("FastFP8Dinov3Encoder only supports n=1 feature extraction")

        use_delayed = _parse_bool_env("FLOWHMR_FP8_DELAYED", False)
        use_graph = _parse_bool_env("FLOWHMR_HIP_GRAPH", False) and x.is_cuda

        B, _, img_h, img_w = x.shape
        H_p = img_h // self.patch_size
        W_p = img_w // self.patch_size
        N = 1 + self.n_storage_tokens + H_p * W_p
        sc = self._get_scratch(B, N, x.device)

        # Ensure delayed absmax_sites is seeded on the very first pass for this shape
        if use_delayed and not sc["delayed_ready"]:
            out = self._forward_eager_impl(x, reshape=reshape, norm=norm, use_delayed=True)
            return (out,)

        if use_graph:
            gkey = (B, img_h, img_w, bool(norm), bool(reshape), bool(use_delayed), str(x.device))
            entry = self._graphs.get(gkey)
            if entry is not None:
                graph, static_x, static_out = entry
                static_x.copy_(x)
                graph.replay()
                return (static_out.clone(),)

            if gkey not in self._graph_failed_keys:
                try:
                    if len(self._graphs) >= 2:
                        self._graphs.clear()
                    static_x = x.clone()
                    # Warmup once on current stream before capture
                    _ = self._forward_eager_impl(
                        static_x, reshape=reshape, norm=norm, use_delayed=use_delayed
                    )
                    torch.cuda.synchronize(x.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        static_out = self._forward_eager_impl(
                            static_x, reshape=reshape, norm=norm, use_delayed=use_delayed
                        )
                    self._graphs[gkey] = (graph, static_x, static_out)
                    return (static_out.clone(),)
                except Exception:
                    self._graph_failed_keys.add(gkey)

        out = self._forward_eager_impl(x, reshape=reshape, norm=norm, use_delayed=use_delayed)
        return (out,)


def apply_fp8_dinov3(sam_model: nn.Module, device: torch.device) -> bool:
    """Convert SAM 3D Body's DINOv3 backbone to native FP8 + pure HIP kernels."""
    backbone = getattr(sam_model, "backbone", None)
    encoder = getattr(backbone, "encoder", None)
    if encoder is None or isinstance(encoder, FastFP8Dinov3Encoder):
        return False
    blocks = getattr(encoder, "blocks", None)
    if not blocks or not hasattr(blocks[0].mlp, "w1"):
        return False

    fast_encoder = FastFP8Dinov3Encoder(encoder).to(device)
    backbone.encoder = fast_encoder
    sam_model.backbone_dtype = torch.float16
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True
