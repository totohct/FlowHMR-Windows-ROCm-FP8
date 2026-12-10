"""Pure HIP device kernels for RDNA4 FP8 quantization, fused Transformer epilogues, and warp_affine."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import threading
from typing import Optional

import torch

from .runtime import HipKernelModule, current_hip_arch


_KERNEL_SOURCE = r"""
#define FP8_MAX 448.0f

__device__ __forceinline__ unsigned int float_to_u32(float f) {
    return __builtin_bit_cast(unsigned int, f);
}

__device__ __forceinline__ float u32_to_float(unsigned int u) {
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}

__device__ __forceinline__ float wave_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, __shared__ float* smem) {
    int tid = threadIdx.x;
    v = wave_reduce_sum(v);
    if ((tid & 31) == 0) {
        smem[tid >> 5] = v;
    }
    __syncthreads();
    if (tid < 32) {
        int nwarps = blockDim.x >> 5;
        float w = (tid < nwarps) ? smem[tid] : 0.0f;
        w = wave_reduce_sum(w);
        if (tid == 0) smem[0] = w;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float v, __shared__ float* smem) {
    int tid = threadIdx.x;
    v = wave_reduce_max(v);
    if ((tid & 31) == 0) {
        smem[tid >> 5] = v;
    }
    __syncthreads();
    if (tid < 32) {
        int nwarps = blockDim.x >> 5;
        float w = (tid < nwarps) ? smem[tid] : 0.0f;
        w = wave_reduce_max(w);
        if (tid == 0) smem[0] = w;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ unsigned char cvt_f32_to_fp8(float v) {
    v = fminf(fmaxf(v, -FP8_MAX), FP8_MAX);
    unsigned int p = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false);
    return (unsigned char)(p & 0xFFu);
}

__device__ __forceinline__ unsigned int cvt_2f32_to_fp8x2(float v0, float v1) {
    v0 = fminf(fmaxf(v0, -FP8_MAX), FP8_MAX);
    v1 = fminf(fmaxf(v1, -FP8_MAX), FP8_MAX);
    return __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, 0, false) & 0xFFFFu;
}

__device__ __forceinline__ uint2 pack_8f32_to_uint2(const float* y, float inv_scale) {
    unsigned int p0 = cvt_2f32_to_fp8x2(y[0] * inv_scale, y[1] * inv_scale);
    unsigned int p1 = cvt_2f32_to_fp8x2(y[2] * inv_scale, y[3] * inv_scale);
    unsigned int p2 = cvt_2f32_to_fp8x2(y[4] * inv_scale, y[5] * inv_scale);
    unsigned int p3 = cvt_2f32_to_fp8x2(y[6] * inv_scale, y[7] * inv_scale);
    uint2 packed;
    packed.x = p0 | (p1 << 16);
    packed.y = p2 | (p3 << 16);
    return packed;
}

// ---------------------------------------------------------------------------
// 0. Compute-stream zeroing & delayed-scale prologue
// ---------------------------------------------------------------------------
extern "C" __global__ void zero_u32(unsigned int* __restrict__ p) {
    *p = 0u;
}

extern "C" __global__ void update_delayed_scales_and_zero(
    unsigned int* __restrict__ absmax_cur,
    float* __restrict__ scale_out,
    int n_sites
) {
    for (int s = threadIdx.x; s < n_sites; s += blockDim.x) {
        float amax = u32_to_float(absmax_cur[s]);
        scale_out[s] = fmaxf(amax, 1e-12f) * (1.0f / FP8_MAX);
        absmax_cur[s] = 0u;
    }
}

// ---------------------------------------------------------------------------
// 1. Global FP16 absmax reduction (for tensors not produced by a fused norm)
// ---------------------------------------------------------------------------
extern "C" __global__ void absmax_fp16(
    const _Float16* __restrict__ x,
    unsigned int* __restrict__ absmax_u32,
    int n
) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int idx = (blockIdx.x * blockDim.x + tid);
    int stride = gridDim.x * blockDim.x;
    float tmax = 0.0f;

    int vec_n = n >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    for (int i = idx; i < vec_n; i += stride) {
        uint4 v = x4[i];
        const _Float16* h = reinterpret_cast<const _Float16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            tmax = fmaxf(tmax, fabsf((float)h[k]));
        }
    }
    for (int i = (vec_n << 3) + idx; i < n; i += stride) {
        tmax = fmaxf(tmax, fabsf((float)x[i]));
    }

    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-sync FP16 -> OCP FP8 e4m3fn quantization using GPU absmax
//    Optionally clears next_absmax_u32 for ping-pong zero-bubble execution.
// ---------------------------------------------------------------------------
extern "C" __global__ void quant_fp16_to_fp8_e4m3(
    const _Float16* __restrict__ x,
    unsigned char* __restrict__ out_fp8,
    const unsigned int* __restrict__ absmax_u32,
    float* __restrict__ scale_out,
    unsigned int* __restrict__ next_absmax_u32,
    int n
) {
    float absmax = u32_to_float(absmax_u32[0]);
    float scale = fmaxf(absmax, 1e-12f) * (1.0f / FP8_MAX);
    float inv_scale = 1.0f / scale;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    if (idx == 0) {
        scale_out[0] = scale;
        if (next_absmax_u32) {
            *next_absmax_u32 = 0u;
        }
    }
    int stride = gridDim.x * blockDim.x;

    int vec_n = n >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint2* out2 = reinterpret_cast<uint2*>(out_fp8);
    for (int i = idx; i < vec_n; i += stride) {
        uint4 v = x4[i];
        const _Float16* h = reinterpret_cast<const _Float16*>(&v);
        unsigned int p0 = cvt_2f32_to_fp8x2((float)h[0] * inv_scale, (float)h[1] * inv_scale);
        unsigned int p1 = cvt_2f32_to_fp8x2((float)h[2] * inv_scale, (float)h[3] * inv_scale);
        unsigned int p2 = cvt_2f32_to_fp8x2((float)h[4] * inv_scale, (float)h[5] * inv_scale);
        unsigned int p3 = cvt_2f32_to_fp8x2((float)h[6] * inv_scale, (float)h[7] * inv_scale);
        uint2 packed;
        packed.x = p0 | (p1 << 16);
        packed.y = p2 | (p3 << 16);
        out2[i] = packed;
    }
    for (int i = (vec_n << 3) + idx; i < n; i += stride) {
        out_fp8[i] = cvt_f32_to_fp8((float)x[i] * inv_scale);
    }
}

// ---------------------------------------------------------------------------
// 3. 1-Wave32 register-resident LayerNorm (C == 1280)
//    8 independent Wave32 workers per 256-thread block, persistent grid-strided
//    (<= 512 blocks), pure __shfl_xor per row (zero __syncthreads() in row loop),
//    1 atomicMax per block at exit.
// ---------------------------------------------------------------------------
template <int K_ITERS, bool DELAYED_FP8>
__device__ __forceinline__ void layernorm_wave_impl(
    const _Float16* __restrict__ x,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    void* __restrict__ out_ptr,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    float eps,
    int M,
    int C
) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwaves = blockDim.x >> 5;
    const uint4* w8 = ln_w ? reinterpret_cast<const uint4*>(ln_w) : nullptr;
    const uint4* b8 = ln_b ? reinterpret_cast<const uint4*>(ln_b) : nullptr;
    float inv_C = 1.0f / (float)C;
    float inv_scale = DELAYED_FP8 ? (1.0f / scale_ptr[0]) : 1.0f;
    float tmax = 0.0f;

    int row_stride = gridDim.x * nwaves;
    for (int row = blockIdx.x * nwaves + wid; row < M; row += row_stride) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)row * C);
        uint4 xv[K_ITERS];
        float sum = 0.0f;
        float sum_sq = 0.0f;

        #pragma unroll
        for (int k = 0; k < K_ITERS; ++k) {
            int c8 = k * 32 + lane;
            uint4 v = x8[c8];
            xv[k] = v;
            const _Float16* h = reinterpret_cast<const _Float16*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float fv = (float)h[j];
                sum += fv;
                sum_sq += fv * fv;
            }
        }

        float mean = wave_reduce_sum(sum) * inv_C;
        float ex2 = wave_reduce_sum(sum_sq) * inv_C;
        float var = fmaxf(ex2 - mean * mean, 0.0f);
        float inv_std = rsqrtf(var + eps);

        if constexpr (DELAYED_FP8) {
            uint2* out_fp8_8 = reinterpret_cast<uint2*>(
                reinterpret_cast<unsigned char*>(out_ptr) + (size_t)row * C
            );
            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                int c8 = k * 32 + lane;
                const _Float16* vh = reinterpret_cast<const _Float16*>(&xv[k]);
                uint4 wv = w8 ? w8[c8] : uint4{};
                uint4 bv = b8 ? b8[c8] : uint4{};
                const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
                const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
                float yf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float w = w8 ? (float)wh[j] : 1.0f;
                    float b = b8 ? (float)bh[j] : 0.0f;
                    float y = (((float)vh[j] - mean) * inv_std) * w + b;
                    yf[j] = y;
                    tmax = fmaxf(tmax, fabsf(y));
                }
                out_fp8_8[c8] = pack_8f32_to_uint2(yf, inv_scale);
            }
        } else {
            uint4* out8 = reinterpret_cast<uint4*>(
                reinterpret_cast<_Float16*>(out_ptr) + (size_t)row * C
            );
            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                int c8 = k * 32 + lane;
                const _Float16* vh = reinterpret_cast<const _Float16*>(&xv[k]);
                uint4 wv = w8 ? w8[c8] : uint4{};
                uint4 bv = b8 ? b8[c8] : uint4{};
                const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
                const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
                _Float16 yh[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float w = w8 ? (float)wh[j] : 1.0f;
                    float b = b8 ? (float)bh[j] : 0.0f;
                    float y = (((float)vh[j] - mean) * inv_std) * w + b;
                    yh[j] = (_Float16)y;
                    tmax = fmaxf(tmax, fabsf(y));
                }
                out8[c8] = *reinterpret_cast<const uint4*>(yh);
            }
        }
    }

    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

extern "C" __global__ void layernorm_fp16_absmax_c1280(
    const _Float16* __restrict__ x,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    _Float16* __restrict__ out,
    unsigned int* __restrict__ absmax_u32,
    float eps,
    int M,
    int C
) {
    layernorm_wave_impl<5, false>(x, ln_w, ln_b, out, absmax_u32, nullptr, eps, M, C);
}

extern "C" __global__ void layernorm_fp8_delayed_c1280(
    const _Float16* __restrict__ x,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    unsigned char* __restrict__ out_fp8,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    float eps,
    int M,
    int C
) {
    layernorm_wave_impl<5, true>(x, ln_w, ln_b, out_fp8, absmax_u32, scale_ptr, eps, M, C);
}

extern "C" __global__ void layernorm_fp16_absmax(
    const _Float16* __restrict__ x,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    _Float16* __restrict__ out,
    unsigned int* __restrict__ absmax_u32,
    float eps,
    int C
) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const _Float16* x_row = x + (size_t)row * C;
    _Float16* out_row = out + (size_t)row * C;

    if ((C & 7) == 0) {
        int C8 = C >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x_row);
        const uint4* w8 = ln_w ? reinterpret_cast<const uint4*>(ln_w) : nullptr;
        const uint4* b8 = ln_b ? reinterpret_cast<const uint4*>(ln_b) : nullptr;
        uint4* out8 = reinterpret_cast<uint4*>(out_row);

        float vals[8];
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (int c8 = tid; c8 < C8; c8 += 256) {
            uint4 v = x8[c8];
            const _Float16* h = reinterpret_cast<const _Float16*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float fv = (float)h[j];
                if (c8 == tid) vals[j] = fv;
                sum += fv;
                sum_sq += fv * fv;
            }
        }

        float mean = block_reduce_sum(sum, smem) / (float)C;
        float ex2 = block_reduce_sum(sum_sq, smem) / (float)C;
        float var = fmaxf(ex2 - mean * mean, 0.0f);
        float inv_std = rsqrtf(var + eps);

        float tmax = 0.0f;
        for (int c8 = tid; c8 < C8; c8 += 256) {
            uint4 v = (c8 == tid) ? uint4{} : x8[c8];
            const _Float16* vh = reinterpret_cast<const _Float16*>(&v);
            uint4 wv = w8 ? w8[c8] : uint4{};
            uint4 bv = b8 ? b8[c8] : uint4{};
            const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
            const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
            _Float16 yh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float fv = (c8 == tid) ? vals[j] : (float)vh[j];
                float w = w8 ? (float)wh[j] : 1.0f;
                float b = b8 ? (float)bh[j] : 0.0f;
                float y = ((fv - mean) * inv_std) * w + b;
                yh[j] = (_Float16)y;
                tmax = fmaxf(tmax, fabsf(y));
            }
            out8[c8] = *reinterpret_cast<const uint4*>(yh);
        }
        float bmax = block_reduce_max(tmax, smem);
        if (tid == 0 && bmax > 0.0f) {
            atomicMax(absmax_u32, float_to_u32(bmax));
        }
        return;
    }

    float vals[8];
    float sum = 0.0f;
    float sum_sq = 0.0f;
    int k = 0;
    for (int c = tid; c < C; c += 256) {
        float v = (float)x_row[c];
        if (k < 8) vals[k] = v;
        sum += v;
        sum_sq += v * v;
        ++k;
    }

    float mean = block_reduce_sum(sum, smem) / (float)C;
    float ex2 = block_reduce_sum(sum_sq, smem) / (float)C;
    float var = fmaxf(ex2 - mean * mean, 0.0f);
    float inv_std = rsqrtf(var + eps);

    float tmax = 0.0f;
    k = 0;
    for (int c = tid; c < C; c += 256) {
        float v = (k < 8) ? vals[k] : (float)x_row[c];
        float w = ln_w ? (float)ln_w[c] : 1.0f;
        float b = ln_b ? (float)ln_b[c] : 0.0f;
        float y = ((v - mean) * inv_std) * w + b;
        out_row[c] = (_Float16)y;
        tmax = fmaxf(tmax, fabsf(y));
        ++k;
    }
    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

// ---------------------------------------------------------------------------
// 4. 1-Wave32 register-resident Fused Residual + LayerScale + LayerNorm
//    (+ optional direct-to-FP8 delayed epilogue)
// ---------------------------------------------------------------------------
template <int K_ITERS, bool DELAYED_FP8>
__device__ __forceinline__ void residual_ls_layernorm_wave_impl(
    _Float16* __restrict__ x,
    const _Float16* __restrict__ proj_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    const _Float16* __restrict__ ls_gamma,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    void* __restrict__ out_ptr,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    float eps,
    int M,
    int C
) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwaves = blockDim.x >> 5;
    const uint4* sw8 = sw_ratio ? reinterpret_cast<const uint4*>(sw_ratio) : nullptr;
    const uint4* bi8 = bias ? reinterpret_cast<const uint4*>(bias) : nullptr;
    const uint4* ls8 = ls_gamma ? reinterpret_cast<const uint4*>(ls_gamma) : nullptr;
    const uint4* w8 = ln_w ? reinterpret_cast<const uint4*>(ln_w) : nullptr;
    const uint4* b8 = ln_b ? reinterpret_cast<const uint4*>(ln_b) : nullptr;
    float inv_C = 1.0f / (float)C;
    float inv_scale = DELAYED_FP8 ? (1.0f / scale_ptr[0]) : 1.0f;
    float tmax = 0.0f;

    int row_stride = gridDim.x * nwaves;
    for (int row = blockIdx.x * nwaves + wid; row < M; row += row_stride) {
        uint4* x8 = reinterpret_cast<uint4*>(x + (size_t)row * C);
        const uint4* p8 = reinterpret_cast<const uint4*>(proj_raw + (size_t)row * C);
        uint4 xv[K_ITERS];
        float sum = 0.0f;
        float sum_sq = 0.0f;

        #pragma unroll
        for (int k = 0; k < K_ITERS; ++k) {
            int c8 = k * 32 + lane;
            uint4 xold = x8[c8];
            uint4 pv = p8[c8];
            uint4 swv = sw8 ? sw8[c8] : uint4{};
            uint4 biv = bi8 ? bi8[c8] : uint4{};
            uint4 lsv = ls8 ? ls8[c8] : uint4{};
            const _Float16* xh = reinterpret_cast<const _Float16*>(&xold);
            const _Float16* ph = reinterpret_cast<const _Float16*>(&pv);
            const _Float16* swh = reinterpret_cast<const _Float16*>(&swv);
            const _Float16* bih = reinterpret_cast<const _Float16*>(&biv);
            const _Float16* lsh = reinterpret_cast<const _Float16*>(&lsv);
            _Float16 ox[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p = (float)ph[j];
                if (sw8) p *= (float)swh[j];
                if (bi8) p += (float)bih[j];
                if (ls8) p *= (float)lsh[j];
                float v = (float)xh[j] + p;
                ox[j] = (_Float16)v;
                sum += v;
                sum_sq += v * v;
            }
            uint4 ox_u = *reinterpret_cast<const uint4*>(ox);
            x8[c8] = ox_u;
            xv[k] = ox_u;
        }

        float mean = wave_reduce_sum(sum) * inv_C;
        float ex2 = wave_reduce_sum(sum_sq) * inv_C;
        float var = fmaxf(ex2 - mean * mean, 0.0f);
        float inv_std = rsqrtf(var + eps);

        if constexpr (DELAYED_FP8) {
            uint2* out_fp8_8 = reinterpret_cast<uint2*>(
                reinterpret_cast<unsigned char*>(out_ptr) + (size_t)row * C
            );
            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                int c8 = k * 32 + lane;
                const _Float16* xh = reinterpret_cast<const _Float16*>(&xv[k]);
                uint4 wv = w8 ? w8[c8] : uint4{};
                uint4 bv = b8 ? b8[c8] : uint4{};
                const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
                const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
                float yf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float w = w8 ? (float)wh[j] : 1.0f;
                    float b = b8 ? (float)bh[j] : 0.0f;
                    float y = (((float)xh[j] - mean) * inv_std) * w + b;
                    yf[j] = y;
                    tmax = fmaxf(tmax, fabsf(y));
                }
                out_fp8_8[c8] = pack_8f32_to_uint2(yf, inv_scale);
            }
        } else {
            uint4* out8 = reinterpret_cast<uint4*>(
                reinterpret_cast<_Float16*>(out_ptr) + (size_t)row * C
            );
            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                int c8 = k * 32 + lane;
                const _Float16* xh = reinterpret_cast<const _Float16*>(&xv[k]);
                uint4 wv = w8 ? w8[c8] : uint4{};
                uint4 bv = b8 ? b8[c8] : uint4{};
                const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
                const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
                _Float16 yh[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float w = w8 ? (float)wh[j] : 1.0f;
                    float b = b8 ? (float)bh[j] : 0.0f;
                    float y = (((float)xh[j] - mean) * inv_std) * w + b;
                    yh[j] = (_Float16)y;
                    tmax = fmaxf(tmax, fabsf(y));
                }
                out8[c8] = *reinterpret_cast<const uint4*>(yh);
            }
        }
    }

    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

extern "C" __global__ void fused_residual_ls_layernorm_absmax_c1280(
    _Float16* __restrict__ x,
    const _Float16* __restrict__ proj_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    const _Float16* __restrict__ ls_gamma,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    _Float16* __restrict__ out_norm,
    unsigned int* __restrict__ absmax_u32,
    float eps,
    int M,
    int C
) {
    residual_ls_layernorm_wave_impl<5, false>(
        x, proj_raw, sw_ratio, bias, ls_gamma, ln_w, ln_b,
        out_norm, absmax_u32, nullptr, eps, M, C
    );
}

extern "C" __global__ void fused_residual_ls_layernorm_fp8_delayed_c1280(
    _Float16* __restrict__ x,
    const _Float16* __restrict__ proj_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    const _Float16* __restrict__ ls_gamma,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    unsigned char* __restrict__ out_fp8,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    float eps,
    int M,
    int C
) {
    residual_ls_layernorm_wave_impl<5, true>(
        x, proj_raw, sw_ratio, bias, ls_gamma, ln_w, ln_b,
        out_fp8, absmax_u32, scale_ptr, eps, M, C
    );
}

extern "C" __global__ void fused_residual_ls_layernorm_absmax(
    _Float16* __restrict__ x,
    const _Float16* __restrict__ proj_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    const _Float16* __restrict__ ls_gamma,
    const _Float16* __restrict__ ln_w,
    const _Float16* __restrict__ ln_b,
    _Float16* __restrict__ out_norm,
    unsigned int* __restrict__ absmax_u32,
    float eps,
    int C
) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    _Float16* x_row = x + (size_t)row * C;
    const _Float16* p_row = proj_raw + (size_t)row * C;
    _Float16* out_row = out_norm + (size_t)row * C;

    if ((C & 7) == 0) {
        int C8 = C >> 3;
        uint4* x8 = reinterpret_cast<uint4*>(x_row);
        const uint4* p8 = reinterpret_cast<const uint4*>(p_row);
        const uint4* sw8 = sw_ratio ? reinterpret_cast<const uint4*>(sw_ratio) : nullptr;
        const uint4* bi8 = bias ? reinterpret_cast<const uint4*>(bias) : nullptr;
        const uint4* ls8 = ls_gamma ? reinterpret_cast<const uint4*>(ls_gamma) : nullptr;
        const uint4* w8 = ln_w ? reinterpret_cast<const uint4*>(ln_w) : nullptr;
        const uint4* b8 = ln_b ? reinterpret_cast<const uint4*>(ln_b) : nullptr;
        uint4* out8 = reinterpret_cast<uint4*>(out_row);

        float vals[8];
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (int c8 = tid; c8 < C8; c8 += 256) {
            uint4 xv = x8[c8];
            uint4 pv = p8[c8];
            uint4 swv = sw8 ? sw8[c8] : uint4{};
            uint4 biv = bi8 ? bi8[c8] : uint4{};
            uint4 lsv = ls8 ? ls8[c8] : uint4{};
            const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
            const _Float16* ph = reinterpret_cast<const _Float16*>(&pv);
            const _Float16* swh = reinterpret_cast<const _Float16*>(&swv);
            const _Float16* bih = reinterpret_cast<const _Float16*>(&biv);
            const _Float16* lsh = reinterpret_cast<const _Float16*>(&lsv);
            _Float16 ox[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p = (float)ph[j];
                if (sw8) p *= (float)swh[j];
                if (bi8) p += (float)bih[j];
                if (ls8) p *= (float)lsh[j];
                float v = (float)xh[j] + p;
                ox[j] = (_Float16)v;
                if (c8 == tid) vals[j] = v;
                sum += v;
                sum_sq += v * v;
            }
            x8[c8] = *reinterpret_cast<const uint4*>(ox);
        }

        float mean = block_reduce_sum(sum, smem) / (float)C;
        float ex2 = block_reduce_sum(sum_sq, smem) / (float)C;
        float var = fmaxf(ex2 - mean * mean, 0.0f);
        float inv_std = rsqrtf(var + eps);

        float tmax = 0.0f;
        for (int c8 = tid; c8 < C8; c8 += 256) {
            uint4 xv = (c8 == tid) ? uint4{} : x8[c8];
            const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
            uint4 wv = w8 ? w8[c8] : uint4{};
            uint4 bv = b8 ? b8[c8] : uint4{};
            const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
            const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
            _Float16 yh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float fv = (c8 == tid) ? vals[j] : (float)xh[j];
                float w = w8 ? (float)wh[j] : 1.0f;
                float b = b8 ? (float)bh[j] : 0.0f;
                float y = ((fv - mean) * inv_std) * w + b;
                yh[j] = (_Float16)y;
                tmax = fmaxf(tmax, fabsf(y));
            }
            out8[c8] = *reinterpret_cast<const uint4*>(yh);
        }
        float bmax = block_reduce_max(tmax, smem);
        if (tid == 0 && bmax > 0.0f) {
            atomicMax(absmax_u32, float_to_u32(bmax));
        }
        return;
    }

    float vals[8];
    float sum = 0.0f;
    float sum_sq = 0.0f;
    int k = 0;
    for (int c = tid; c < C; c += 256) {
        float p = (float)p_row[c];
        if (sw_ratio) p *= (float)sw_ratio[c];
        if (bias) p += (float)bias[c];
        if (ls_gamma) p *= (float)ls_gamma[c];
        float v = (float)x_row[c] + p;
        x_row[c] = (_Float16)v;
        if (k < 8) vals[k] = v;
        sum += v;
        sum_sq += v * v;
        ++k;
    }

    float mean = block_reduce_sum(sum, smem) / (float)C;
    float ex2 = block_reduce_sum(sum_sq, smem) / (float)C;
    float var = fmaxf(ex2 - mean * mean, 0.0f);
    float inv_std = rsqrtf(var + eps);

    float tmax = 0.0f;
    k = 0;
    for (int c = tid; c < C; c += 256) {
        float v = (k < 8) ? vals[k] : (float)x_row[c];
        float w = ln_w ? (float)ln_w[c] : 1.0f;
        float b = ln_b ? (float)ln_b[c] : 0.0f;
        float y = ((v - mean) * inv_std) * w + b;
        out_row[c] = (_Float16)y;
        tmax = fmaxf(tmax, fabsf(y));
        ++k;
    }
    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

// ---------------------------------------------------------------------------
// 5. Fused residual + LayerScale + scale-ratio + bias (final block end)
// ---------------------------------------------------------------------------
extern "C" __global__ void fused_residual_ls_only(
    _Float16* __restrict__ x,
    const _Float16* __restrict__ proj_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    const _Float16* __restrict__ ls_gamma,
    int total,
    int C
) {
    if ((C & 7) == 0 && (total & 7) == 0) {
        int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
        int total8 = total >> 3;
        if (idx8 >= total8) return;
        int C8 = C >> 3;
        int c8 = idx8 % C8;

        uint4* x8 = reinterpret_cast<uint4*>(x);
        const uint4* p8 = reinterpret_cast<const uint4*>(proj_raw);
        uint4 xv = x8[idx8];
        uint4 pv = p8[idx8];
        uint4 swv = sw_ratio ? reinterpret_cast<const uint4*>(sw_ratio)[c8] : uint4{};
        uint4 biv = bias ? reinterpret_cast<const uint4*>(bias)[c8] : uint4{};
        uint4 lsv = ls_gamma ? reinterpret_cast<const uint4*>(ls_gamma)[c8] : uint4{};
        const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
        const _Float16* ph = reinterpret_cast<const _Float16*>(&pv);
        const _Float16* swh = reinterpret_cast<const _Float16*>(&swv);
        const _Float16* bih = reinterpret_cast<const _Float16*>(&biv);
        const _Float16* lsh = reinterpret_cast<const _Float16*>(&lsv);
        _Float16 ox[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = (float)ph[j];
            if (sw_ratio) p *= (float)swh[j];
            if (bias) p += (float)bih[j];
            if (ls_gamma) p *= (float)lsh[j];
            ox[j] = (_Float16)((float)xh[j] + p);
        }
        x8[idx8] = *reinterpret_cast<const uint4*>(ox);
        return;
    }

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float p = (float)proj_raw[idx];
    if (sw_ratio) p *= (float)sw_ratio[c];
    if (bias) p += (float)bias[c];
    if (ls_gamma) p *= (float)ls_gamma[c];
    x[idx] = (_Float16)((float)x[idx] + p);
}

// ---------------------------------------------------------------------------
// 6. Persistent grid-strided SwiGLU + absmax (<= 512 blocks, 1 atomicMax/block)
//    (+ direct-to-FP8 delayed variant)
// ---------------------------------------------------------------------------
template <bool DELAYED_FP8>
__device__ __forceinline__ void swiglu_impl(
    const _Float16* __restrict__ w12_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    void* __restrict__ out_ptr,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    int M,
    int H
) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    float tmax = 0.0f;
    float inv_scale = DELAYED_FP8 ? (1.0f / scale_ptr[0]) : 1.0f;

    if ((H & 7) == 0) {
        int H8 = H >> 3;
        const uint4* sw1_8 = sw_ratio ? reinterpret_cast<const uint4*>(sw_ratio) : nullptr;
        const uint4* sw2_8 = sw_ratio ? reinterpret_cast<const uint4*>(sw_ratio + H) : nullptr;
        const uint4* b1_8 = bias ? reinterpret_cast<const uint4*>(bias) : nullptr;
        const uint4* b2_8 = bias ? reinterpret_cast<const uint4*>(bias + H) : nullptr;

        for (int row = blockIdx.x; row < M; row += gridDim.x) {
            const _Float16* w1_row = w12_raw + (size_t)row * (2 * H);
            const _Float16* w2_row = w1_row + H;
            const uint4* w1_8 = reinterpret_cast<const uint4*>(w1_row);
            const uint4* w2_8 = reinterpret_cast<const uint4*>(w2_row);

            if constexpr (DELAYED_FP8) {
                uint2* out_fp8_8 = reinterpret_cast<uint2*>(
                    reinterpret_cast<unsigned char*>(out_ptr) + (size_t)row * H
                );
                for (int c8 = tid; c8 < H8; c8 += 256) {
                    uint4 av = w1_8[c8];
                    uint4 bv = w2_8[c8];
                    uint4 sw1 = sw1_8 ? sw1_8[c8] : uint4{};
                    uint4 sw2 = sw2_8 ? sw2_8[c8] : uint4{};
                    uint4 bi1 = b1_8 ? b1_8[c8] : uint4{};
                    uint4 bi2 = b2_8 ? b2_8[c8] : uint4{};
                    const _Float16* ah = reinterpret_cast<const _Float16*>(&av);
                    const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
                    const _Float16* s1h = reinterpret_cast<const _Float16*>(&sw1);
                    const _Float16* s2h = reinterpret_cast<const _Float16*>(&sw2);
                    const _Float16* b1h = reinterpret_cast<const _Float16*>(&bi1);
                    const _Float16* b2h = reinterpret_cast<const _Float16*>(&bi2);
                    float yf[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float a = (float)ah[j];
                        float b = (float)bh[j];
                        if (sw1_8) {
                            a *= (float)s1h[j];
                            b *= (float)s2h[j];
                        }
                        if (b1_8) {
                            a += (float)b1h[j];
                            b += (float)b2h[j];
                        }
                        float sig = 1.0f / (1.0f + __expf(-a));
                        float y = (a * sig) * b;
                        yf[j] = y;
                        tmax = fmaxf(tmax, fabsf(y));
                    }
                    out_fp8_8[c8] = pack_8f32_to_uint2(yf, inv_scale);
                }
            } else {
                uint4* out8 = reinterpret_cast<uint4*>(
                    reinterpret_cast<_Float16*>(out_ptr) + (size_t)row * H
                );
                for (int c8 = tid; c8 < H8; c8 += 256) {
                    uint4 av = w1_8[c8];
                    uint4 bv = w2_8[c8];
                    uint4 sw1 = sw1_8 ? sw1_8[c8] : uint4{};
                    uint4 sw2 = sw2_8 ? sw2_8[c8] : uint4{};
                    uint4 bi1 = b1_8 ? b1_8[c8] : uint4{};
                    uint4 bi2 = b2_8 ? b2_8[c8] : uint4{};
                    const _Float16* ah = reinterpret_cast<const _Float16*>(&av);
                    const _Float16* bh = reinterpret_cast<const _Float16*>(&bv);
                    const _Float16* s1h = reinterpret_cast<const _Float16*>(&sw1);
                    const _Float16* s2h = reinterpret_cast<const _Float16*>(&sw2);
                    const _Float16* b1h = reinterpret_cast<const _Float16*>(&bi1);
                    const _Float16* b2h = reinterpret_cast<const _Float16*>(&bi2);
                    _Float16 yh[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float a = (float)ah[j];
                        float b = (float)bh[j];
                        if (sw1_8) {
                            a *= (float)s1h[j];
                            b *= (float)s2h[j];
                        }
                        if (b1_8) {
                            a += (float)b1h[j];
                            b += (float)b2h[j];
                        }
                        float sig = 1.0f / (1.0f + __expf(-a));
                        float y = (a * sig) * b;
                        yh[j] = (_Float16)y;
                        tmax = fmaxf(tmax, fabsf(y));
                    }
                    out8[c8] = *reinterpret_cast<const uint4*>(yh);
                }
            }
        }
    } else {
        for (int row = blockIdx.x; row < M; row += gridDim.x) {
            const _Float16* w1_row = w12_raw + (size_t)row * (2 * H);
            const _Float16* w2_row = w1_row + H;
            for (int c = tid; c < H; c += 256) {
                float a = (float)w1_row[c];
                float b = (float)w2_row[c];
                if (sw_ratio) {
                    a *= (float)sw_ratio[c];
                    b *= (float)sw_ratio[H + c];
                }
                if (bias) {
                    a += (float)bias[c];
                    b += (float)bias[H + c];
                }
                float sig = 1.0f / (1.0f + __expf(-a));
                float y = (a * sig) * b;
                if constexpr (DELAYED_FP8) {
                    reinterpret_cast<unsigned char*>(out_ptr)[(size_t)row * H + c] = cvt_f32_to_fp8(y * inv_scale);
                } else {
                    reinterpret_cast<_Float16*>(out_ptr)[(size_t)row * H + c] = (_Float16)y;
                }
                tmax = fmaxf(tmax, fabsf(y));
            }
        }
    }

    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

extern "C" __global__ void fused_swiglu_absmax(
    const _Float16* __restrict__ w12_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    _Float16* __restrict__ out,
    unsigned int* __restrict__ absmax_u32,
    int M,
    int H
) {
    swiglu_impl<false>(w12_raw, sw_ratio, bias, out, absmax_u32, nullptr, M, H);
}

extern "C" __global__ void fused_swiglu_fp8_delayed(
    const _Float16* __restrict__ w12_raw,
    const _Float16* __restrict__ sw_ratio,
    const _Float16* __restrict__ bias,
    unsigned char* __restrict__ out_fp8,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    int M,
    int H
) {
    swiglu_impl<true>(w12_raw, sw_ratio, bias, out_fp8, absmax_u32, scale_ptr, M, H);
}

// ---------------------------------------------------------------------------
// 7. Vectorized QKV scale-ratio/bias + FP16 RoPE + transpose -> (B, H, N, D)
//    uint2 (4x fp16) vectorized path when D % 8 == 0
// ---------------------------------------------------------------------------
extern "C" __global__ void fused_qkv_rope_fp16(
    const _Float16* __restrict__ qkv_raw,  // (B, N, 3*C)
    const _Float16* __restrict__ sw_ratio, // (3*C,) or null
    const _Float16* __restrict__ bias,     // (3*C,) or null
    const _Float16* __restrict__ sin_ptr,  // (HW, D) FP16 or null
    const _Float16* __restrict__ cos_ptr,  // (HW, D) FP16 or null
    _Float16* __restrict__ q_out,          // (B, H, N, D)
    _Float16* __restrict__ k_out,          // (B, H, N, D)
    _Float16* __restrict__ v_out,          // (B, H, N, D)
    int B,
    int N,
    int H,
    int D,
    int prefix
) {
    int n = blockIdx.x;
    int b = blockIdx.y;
    int h = blockIdx.z * blockDim.y + threadIdx.y;
    if (n >= N || b >= B || h >= H) return;

    int C = H * D;
    size_t in_base = ((size_t)b * N + n) * (3 * C);
    size_t out_base = (((size_t)b * H + h) * N + n) * D;

    if ((D & 7) == 0) {
        int d4 = threadIdx.x;
        int half4 = D >> 3;
        if (d4 >= half4) return;
        int d = d4 << 2;
        int half = D >> 1;
        int hd = h * D + d;
        int hd2 = hd + half;

        uint2 q1u = *reinterpret_cast<const uint2*>(qkv_raw + in_base + hd);
        uint2 q2u = *reinterpret_cast<const uint2*>(qkv_raw + in_base + hd2);
        uint2 k1u = *reinterpret_cast<const uint2*>(qkv_raw + in_base + C + hd);
        uint2 k2u = *reinterpret_cast<const uint2*>(qkv_raw + in_base + C + hd2);
        uint2 v1u = *reinterpret_cast<const uint2*>(qkv_raw + in_base + 2 * C + hd);
        uint2 v2u = *reinterpret_cast<const uint2*>(qkv_raw + in_base + 2 * C + hd2);

        const _Float16* q1h = reinterpret_cast<const _Float16*>(&q1u);
        const _Float16* q2h = reinterpret_cast<const _Float16*>(&q2u);
        const _Float16* k1h = reinterpret_cast<const _Float16*>(&k1u);
        const _Float16* k2h = reinterpret_cast<const _Float16*>(&k2u);
        const _Float16* v1h = reinterpret_cast<const _Float16*>(&v1u);
        const _Float16* v2h = reinterpret_cast<const _Float16*>(&v2u);

        float q1[4], q2[4], k1[4], k2[4], v1[4], v2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q1[j] = (float)q1h[j];
            q2[j] = (float)q2h[j];
            k1[j] = (float)k1h[j];
            k2[j] = (float)k2h[j];
            v1[j] = (float)v1h[j];
            v2[j] = (float)v2h[j];
        }

        if (sw_ratio) {
            uint2 sq1u = *reinterpret_cast<const uint2*>(sw_ratio + hd);
            uint2 sq2u = *reinterpret_cast<const uint2*>(sw_ratio + hd2);
            uint2 sk1u = *reinterpret_cast<const uint2*>(sw_ratio + C + hd);
            uint2 sk2u = *reinterpret_cast<const uint2*>(sw_ratio + C + hd2);
            uint2 sv1u = *reinterpret_cast<const uint2*>(sw_ratio + 2 * C + hd);
            uint2 sv2u = *reinterpret_cast<const uint2*>(sw_ratio + 2 * C + hd2);
            const _Float16* sq1 = reinterpret_cast<const _Float16*>(&sq1u);
            const _Float16* sq2 = reinterpret_cast<const _Float16*>(&sq2u);
            const _Float16* sk1 = reinterpret_cast<const _Float16*>(&sk1u);
            const _Float16* sk2 = reinterpret_cast<const _Float16*>(&sk2u);
            const _Float16* sv1 = reinterpret_cast<const _Float16*>(&sv1u);
            const _Float16* sv2 = reinterpret_cast<const _Float16*>(&sv2u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q1[j] *= (float)sq1[j];
                q2[j] *= (float)sq2[j];
                k1[j] *= (float)sk1[j];
                k2[j] *= (float)sk2[j];
                v1[j] *= (float)sv1[j];
                v2[j] *= (float)sv2[j];
            }
        }
        if (bias) {
            uint2 bq1u = *reinterpret_cast<const uint2*>(bias + hd);
            uint2 bq2u = *reinterpret_cast<const uint2*>(bias + hd2);
            uint2 bk1u = *reinterpret_cast<const uint2*>(bias + C + hd);
            uint2 bk2u = *reinterpret_cast<const uint2*>(bias + C + hd2);
            uint2 bv1u = *reinterpret_cast<const uint2*>(bias + 2 * C + hd);
            uint2 bv2u = *reinterpret_cast<const uint2*>(bias + 2 * C + hd2);
            const _Float16* bq1 = reinterpret_cast<const _Float16*>(&bq1u);
            const _Float16* bq2 = reinterpret_cast<const _Float16*>(&bq2u);
            const _Float16* bk1 = reinterpret_cast<const _Float16*>(&bk1u);
            const _Float16* bk2 = reinterpret_cast<const _Float16*>(&bk2u);
            const _Float16* bv1 = reinterpret_cast<const _Float16*>(&bv1u);
            const _Float16* bv2 = reinterpret_cast<const _Float16*>(&bv2u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q1[j] += (float)bq1[j];
                q2[j] += (float)bq2[j];
                k1[j] += (float)bk1[j];
                k2[j] += (float)bk2[j];
                v1[j] += (float)bv1[j];
                v2[j] += (float)bv2[j];
            }
        }

        if (sin_ptr && n >= prefix) {
            size_t r_off = (size_t)(n - prefix) * D + d;
            uint2 s1u = *reinterpret_cast<const uint2*>(sin_ptr + r_off);
            uint2 s2u = *reinterpret_cast<const uint2*>(sin_ptr + r_off + half);
            uint2 c1u = *reinterpret_cast<const uint2*>(cos_ptr + r_off);
            uint2 c2u = *reinterpret_cast<const uint2*>(cos_ptr + r_off + half);
            const _Float16* s1 = reinterpret_cast<const _Float16*>(&s1u);
            const _Float16* s2 = reinterpret_cast<const _Float16*>(&s2u);
            const _Float16* c1 = reinterpret_cast<const _Float16*>(&c1u);
            const _Float16* c2 = reinterpret_cast<const _Float16*>(&c2u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float fs1 = (float)s1[j], fs2 = (float)s2[j];
                float fc1 = (float)c1[j], fc2 = (float)c2[j];
                float nq1 = q1[j] * fc1 - q2[j] * fs1;
                float nq2 = q2[j] * fc2 + q1[j] * fs2;
                float nk1 = k1[j] * fc1 - k2[j] * fs1;
                float nk2 = k2[j] * fc2 + k1[j] * fs2;
                q1[j] = nq1; q2[j] = nq2;
                k1[j] = nk1; k2[j] = nk2;
            }
        }

        _Float16 oq1[4], oq2[4], ok1[4], ok2[4], ov1[4], ov2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            oq1[j] = (_Float16)q1[j]; oq2[j] = (_Float16)q2[j];
            ok1[j] = (_Float16)k1[j]; ok2[j] = (_Float16)k2[j];
            ov1[j] = (_Float16)v1[j]; ov2[j] = (_Float16)v2[j];
        }
        *reinterpret_cast<uint2*>(q_out + out_base + d) = *reinterpret_cast<const uint2*>(oq1);
        *reinterpret_cast<uint2*>(q_out + out_base + d + half) = *reinterpret_cast<const uint2*>(oq2);
        *reinterpret_cast<uint2*>(k_out + out_base + d) = *reinterpret_cast<const uint2*>(ok1);
        *reinterpret_cast<uint2*>(k_out + out_base + d + half) = *reinterpret_cast<const uint2*>(ok2);
        *reinterpret_cast<uint2*>(v_out + out_base + d) = *reinterpret_cast<const uint2*>(ov1);
        *reinterpret_cast<uint2*>(v_out + out_base + d + half) = *reinterpret_cast<const uint2*>(ov2);
        return;
    }

    int d = threadIdx.x;
    int half = D >> 1;
    if (d >= half) return;
    int hd = h * D + d;
    int hd2 = hd + half;

    float q1 = (float)qkv_raw[in_base + hd];
    float q2 = (float)qkv_raw[in_base + hd2];
    float k1 = (float)qkv_raw[in_base + C + hd];
    float k2 = (float)qkv_raw[in_base + C + hd2];
    float v1 = (float)qkv_raw[in_base + 2 * C + hd];
    float v2 = (float)qkv_raw[in_base + 2 * C + hd2];

    if (sw_ratio) {
        q1 *= (float)sw_ratio[hd];
        q2 *= (float)sw_ratio[hd2];
        k1 *= (float)sw_ratio[C + hd];
        k2 *= (float)sw_ratio[C + hd2];
        v1 *= (float)sw_ratio[2 * C + hd];
        v2 *= (float)sw_ratio[2 * C + hd2];
    }
    if (bias) {
        q1 += (float)bias[hd];
        q2 += (float)bias[hd2];
        k1 += (float)bias[C + hd];
        k2 += (float)bias[C + hd2];
        v1 += (float)bias[2 * C + hd];
        v2 += (float)bias[2 * C + hd2];
    }

    if (sin_ptr && n >= prefix) {
        size_t r_off = (size_t)(n - prefix) * D;
        float s1 = (float)sin_ptr[r_off + d];
        float s2 = (float)sin_ptr[r_off + d + half];
        float c1 = (float)cos_ptr[r_off + d];
        float c2 = (float)cos_ptr[r_off + d + half];

        float nq1 = q1 * c1 - q2 * s1;
        float nq2 = q2 * c2 + q1 * s2;
        float nk1 = k1 * c1 - k2 * s1;
        float nk2 = k2 * c2 + k1 * s2;
        q1 = nq1; q2 = nq2;
        k1 = nk1; k2 = nk2;
    }

    q_out[out_base + d] = (_Float16)q1;
    q_out[out_base + d + half] = (_Float16)q2;
    k_out[out_base + d] = (_Float16)k1;
    k_out[out_base + d + half] = (_Float16)k2;
    v_out[out_base + d] = (_Float16)v1;
    v_out[out_base + d + half] = (_Float16)v2;
}

// ---------------------------------------------------------------------------
// 7b. Zero-division attn_out (B, H, N, D) -> flat (B*N, H*D) + absmax
//     (+ direct-to-FP8 delayed variant).
//     Grid = (grid_n, B, 1), zero 64-bit div/mod in the loop, <= 512 blocks.
// ---------------------------------------------------------------------------
template <bool DELAYED_FP8>
__device__ __forceinline__ void attn_out_transpose_impl(
    const _Float16* __restrict__ attn_in,
    void* __restrict__ out_ptr,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    int B,
    int H,
    int N,
    int D
) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int b = blockIdx.y;
    if (b >= B) return;

    int C = H * D;
    float tmax = 0.0f;
    float inv_scale = DELAYED_FP8 ? (1.0f / scale_ptr[0]) : 1.0f;

    if ((D & 7) == 0) {
        int D8 = D >> 3;
        int C8 = C >> 3;
        bool is_pow2 = (D8 & (D8 - 1)) == 0;
        int d8_mask = D8 - 1;
        int d8_shift = is_pow2 ? (__ffs(D8) - 1) : -1;

        const uint4* in8 = reinterpret_cast<const uint4*>(attn_in);
        size_t b_in_base = (size_t)b * H * N * D8;

        for (int n = blockIdx.x; n < N; n += gridDim.x) {
            size_t out_row_off = ((size_t)b * N + n) * C8;
            if constexpr (DELAYED_FP8) {
                uint2* out_fp8_8 = reinterpret_cast<uint2*>(out_ptr) + out_row_off;
                for (int c8 = tid; c8 < C8; c8 += blockDim.x) {
                    int h = (d8_shift >= 0) ? (c8 >> d8_shift) : (c8 / D8);
                    int d8 = (d8_shift >= 0) ? (c8 & d8_mask) : (c8 - h * D8);
                    size_t src_i = b_in_base + ((size_t)h * N + n) * D8 + d8;
                    uint4 v = in8[src_i];
                    const _Float16* h16 = reinterpret_cast<const _Float16*>(&v);
                    float yf[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float fv = (float)h16[j];
                        yf[j] = fv;
                        tmax = fmaxf(tmax, fabsf(fv));
                    }
                    out_fp8_8[c8] = pack_8f32_to_uint2(yf, inv_scale);
                }
            } else {
                uint4* out8 = reinterpret_cast<uint4*>(out_ptr) + out_row_off;
                for (int c8 = tid; c8 < C8; c8 += blockDim.x) {
                    int h = (d8_shift >= 0) ? (c8 >> d8_shift) : (c8 / D8);
                    int d8 = (d8_shift >= 0) ? (c8 & d8_mask) : (c8 - h * D8);
                    size_t src_i = b_in_base + ((size_t)h * N + n) * D8 + d8;
                    uint4 v = in8[src_i];
                    out8[c8] = v;
                    const _Float16* h16 = reinterpret_cast<const _Float16*>(&v);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        tmax = fmaxf(tmax, fabsf((float)h16[j]));
                    }
                }
            }
        }
    } else {
        size_t b_in_base = (size_t)b * H * N * D;
        for (int n = blockIdx.x; n < N; n += gridDim.x) {
            size_t out_row_off = ((size_t)b * N + n) * C;
            for (int col = tid; col < C; col += blockDim.x) {
                int h = col / D;
                int d = col - h * D;
                size_t src_i = b_in_base + ((size_t)h * N + n) * D + d;
                float fv = (float)attn_in[src_i];
                if constexpr (DELAYED_FP8) {
                    reinterpret_cast<unsigned char*>(out_ptr)[out_row_off + col] = cvt_f32_to_fp8(fv * inv_scale);
                } else {
                    reinterpret_cast<_Float16*>(out_ptr)[out_row_off + col] = (_Float16)fv;
                }
                tmax = fmaxf(tmax, fabsf(fv));
            }
        }
    }

    float bmax = block_reduce_max(tmax, smem);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(absmax_u32, float_to_u32(bmax));
    }
}

extern "C" __global__ void fused_attn_out_transpose_absmax(
    const _Float16* __restrict__ attn_in,
    _Float16* __restrict__ out_flat,
    unsigned int* __restrict__ absmax_u32,
    int B,
    int H,
    int N,
    int D
) {
    attn_out_transpose_impl<false>(attn_in, out_flat, absmax_u32, nullptr, B, H, N, D);
}

extern "C" __global__ void fused_attn_out_transpose_fp8_delayed(
    const _Float16* __restrict__ attn_in,
    unsigned char* __restrict__ out_fp8,
    unsigned int* __restrict__ absmax_u32,
    const float* __restrict__ scale_ptr,
    int B,
    int H,
    int N,
    int D
) {
    attn_out_transpose_impl<true>(attn_in, out_fp8, absmax_u32, scale_ptr, B, H, N, D);
}

// ---------------------------------------------------------------------------
// 7c. RDNA4 Wave32 WMMA FlashAttention-2 (D=64) -> flat (B*N, H*64) + absmax
//     Br = 128 (8 waves x 16), Bc = 32, D = 64. Zero LDS softmax/P/O.
// ---------------------------------------------------------------------------
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef _Float16 fa_fp16x8 __attribute__((ext_vector_type(8)));
typedef float fa_fp32x8 __attribute__((ext_vector_type(8)));

extern "C" __global__ void flash_attn_wmma_f16_d64_absmax(
    const _Float16* __restrict__ Q,
    const _Float16* __restrict__ K,
    const _Float16* __restrict__ V,
    _Float16* __restrict__ O_flat,
    unsigned int* __restrict__ absmax_u32,
    int N,
    int H,
    float scale_log2e
) {
    int q_tile = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int rc = lane & 15;
    int half_g = lane >> 4;
    int k_off = half_g * 8;

    int q_row = q_tile * 128 + wave * 16 + rc;

    size_t bh_off = ((size_t)b * H + h) * (size_t)N * 64;
    const _Float16* Q_bh = Q + bh_off;
    const _Float16* K_bh = K + bh_off;
    const _Float16* V_bh = V + bh_off;

    fa_fp16x8 q_reg[4];
    if (q_row < N) {
        const uint4* q_ptr = reinterpret_cast<const uint4*>(Q_bh + (size_t)q_row * 64);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            uint4 v = q_ptr[dt * 2 + half_g];
            q_reg[dt] = *reinterpret_cast<const fa_fp16x8*>(&v);
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) q_reg[dt] = {};
    }

    __shared__ _Float16 K_smem[32 * 72];
    __shared__ _Float16 V_smem_T[64 * 40];

    fa_fp32x8 o_acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt] = {};

    float m_max = -1e30f;
    float l_sum = 0.0f;

    int n_kv_tiles = (N + 31) >> 5;
    for (int kv_t = 0; kv_t < n_kv_tiles; ++kv_t) {
        int kv_base = kv_t * 32;
        int r = tid >> 3;
        int c8 = tid & 7;
        int gr = kv_base + r;
        uint4 kv = (gr < N) ? reinterpret_cast<const uint4*>(K_bh + (size_t)gr * 64)[c8] : uint4{};
        uint4 vv = (gr < N) ? reinterpret_cast<const uint4*>(V_bh + (size_t)gr * 64)[c8] : uint4{};
        *reinterpret_cast<uint4*>(&K_smem[r * 72 + (c8 << 3)]) = kv;
        const _Float16* vh = reinterpret_cast<const _Float16*>(&vv);
        int d_base = c8 << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            V_smem_T[(d_base + j) * 40 + r] = vh[j];
        }
        __syncthreads();

        fa_fp32x8 s_tile[2];
        float row_max = m_max;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int k_r = kt * 16 + rc;
            fa_fp32x8 acc = {};
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint4 k_vec = *reinterpret_cast<const uint4*>(&K_smem[k_r * 72 + dt * 16 + k_off]);
                fa_fp16x8 kb = *reinterpret_cast<const fa_fp16x8*>(&k_vec);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kb, q_reg[dt], acc);
            }
            int col_base = kv_base + kt * 16 + k_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = col_base + j;
                float val = (c < N) ? (acc[j] * scale_log2e) : -1e30f;
                s_tile[kt][j] = val;
                row_max = fmaxf(row_max, val);
            }
        }
        row_max = fmaxf(row_max, __shfl_xor(row_max, 16));

        float exp_diff = exp2f(m_max - row_max);
        l_sum *= exp_diff;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[dt][j] *= exp_diff;
            }
        }
        m_max = row_max;

        float tile_sum = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            fa_fp16x8 p_reg;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p = exp2f(s_tile[kt][j] - row_max);
                tile_sum += p;
                p_reg[j] = (_Float16)p;
            }
            int v_k_off = kt * 16 + k_off;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int v_col = dt * 16 + rc;
                uint4 v_vec = *reinterpret_cast<const uint4*>(&V_smem_T[v_col * 40 + v_k_off]);
                fa_fp16x8 vb = *reinterpret_cast<const fa_fp16x8*>(&v_vec);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb, p_reg, o_acc[dt]);
            }
        }
        tile_sum += __shfl_xor(tile_sum, 16);
        l_sum += tile_sum;

        __syncthreads();
    }

    float tmax = 0.0f;
    if (q_row < N) {
        float inv_l = 1.0f / l_sum;
        int C = H * 64;
        _Float16* out_row = O_flat + ((size_t)b * N + q_row) * C + h * 64;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            _Float16 oh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = o_acc[dt][j] * inv_l;
                oh[j] = (_Float16)val;
                tmax = fmaxf(tmax, fabsf(val));
            }
            *reinterpret_cast<uint4*>(&out_row[dt * 16 + k_off]) = *reinterpret_cast<const uint4*>(oh);
        }
    }
    if (absmax_u32) {
        __shared__ float wmax[8];
        tmax = wave_reduce_max(tmax);
        if (lane == 0) wmax[wave] = tmax;
        __syncthreads();
        if (tid < 8) {
            float bmax = wmax[tid];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, off));
            }
            if (tid == 0 && bmax > 0.0f) {
                atomicMax(absmax_u32, float_to_u32(bmax));
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// 8. Batched exact OpenCV INTER_LINEAR uint8 affine warp -> NCHW float32 [0,1]
//    Precomputed 1D int64 col/row tables in LDS: ZERO FP64/llrint in pixel loop.
//    Launch: block = (32, 8, 1), grid = (ceil(out_w/32), ceil(out_h/32), N_crops)
// ---------------------------------------------------------------------------
extern "C" __global__ void fused_warp_affine_rgb_fp32(
    const unsigned char* __restrict__ frames, // (F, src_h, src_w, 3)
    const int* __restrict__ crop_frame_idx,   // (N_crops,)
    const unsigned char* __restrict__ flip,   // (N_crops,)
    const double* __restrict__ inv_mats,      // (N_crops, 6)
    float* __restrict__ out_crops,            // (N_crops, 3, out_h, out_w)
    int src_h,
    int src_w,
    int out_h,
    int out_w
) {
    __shared__ long long sx_h_s[32];
    __shared__ long long sy_h_s[32];
    __shared__ long long sx_v_s[32];
    __shared__ long long sy_v_s[32];

    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int tile_x0 = blockIdx.x << 5;
    int tile_y0 = blockIdx.y << 5;
    int crop_idx = blockIdx.z;
    int col = tile_x0 + tid_x;

    const double* m = inv_mats + crop_idx * 6;
    if (tid_y == 0 && col < out_w) {
        sx_h_s[tid_x] = llrint(m[0] * (double)col * 1024.0);
        sy_h_s[tid_x] = llrint(m[3] * (double)col * 1024.0);
    }
    if (tid_y == 1) {
        int r = tile_y0 + tid_x;
        if (r < out_h) {
            sx_v_s[tid_x] = llrint((m[1] * (double)r + m[2]) * 1024.0);
            sy_v_s[tid_x] = llrint((m[4] * (double)r + m[5]) * 1024.0);
        }
    }
    __syncthreads();

    if (col >= out_w) return;

    long long sx_h = sx_h_s[tid_x];
    long long sy_h = sy_h_s[tid_x];
    int fidx = crop_frame_idx[crop_idx];
    bool do_flip = flip && flip[crop_idx];
    const unsigned char* src_img = frames + (size_t)fidx * src_h * src_w * 3;
    size_t plane = (size_t)out_h * out_w;
    float* dst_crop = out_crops + (size_t)crop_idx * 3 * plane;
    const float inv255 = 1.0f / 255.0f;

    for (int ry = tid_y; ry < 32; ry += 8) {
        int row = tile_y0 + ry;
        if (row >= out_h) break;

        long long source_x = (sx_h + sx_v_s[ry] + 16) >> 5;
        long long source_y = (sy_h + sy_v_s[ry] + 16) >> 5;

        int x0 = (int)(source_x >> 5);
        int y0 = (int)(source_y >> 5);
        int fx = (int)(source_x & 31);
        int fy = (int)(source_y & 31);

        int acc0 = 0, acc1 = 0, acc2 = 0;
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            int y = y0 + dy;
            int wy = dy ? fy : (32 - fy);
            if (y >= 0 && y < src_h) {
                const unsigned char* src_row = src_img + (size_t)y * src_w * 3;
                #pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                    int x = x0 + dx;
                    if (x >= 0 && x < src_w) {
                        int w = wy * (dx ? fx : (32 - fx));
                        int rx = do_flip ? (src_w - 1 - x) : x;
                        const unsigned char* p = src_row + rx * 3;
                        acc0 += (int)p[0] * w;
                        acc1 += (int)p[1] * w;
                        acc2 += (int)p[2] * w;
                    }
                }
            }
        }

        unsigned int q0 = (unsigned int)((acc0 + 512) >> 10);
        unsigned int q1 = (unsigned int)((acc1 + 512) >> 10);
        unsigned int q2 = (unsigned int)((acc2 + 512) >> 10);
        if (q0 > 255u) q0 = 255u;
        if (q1 > 255u) q1 = 255u;
        if (q2 > 255u) q2 = 255u;

        size_t pix = (size_t)row * out_w + col;
        dst_crop[pix] = (float)q0 * inv255;
        dst_crop[plane + pix] = (float)q1 * inv255;
        dst_crop[2 * plane + pix] = (float)q2 * inv255;
    }
}
"""


@lru_cache(maxsize=4)
def get_module(arch: str) -> HipKernelModule:
    return HipKernelModule(_KERNEL_SOURCE, arch)


_TLS = threading.local()

_ARG_1P = (ctypes.c_void_p,)
_ARG_ABSMAX = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
_ARG_DELAYED_INIT = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
_ARG_QUANT = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
)
_ARG_LN_WAVE = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int,
)
_ARG_LN_DELAYED = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_int, ctypes.c_int,
)
_ARG_LN_GEN = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int,
)
_ARG_RES_LN_WAVE = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int,
)
_ARG_RES_LN_DELAYED = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int,
)
_ARG_RES_LN_GEN = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_float, ctypes.c_int,
)
_ARG_RES_ONLY = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
)
_ARG_SWIGLU = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
)
_ARG_SWIGLU_DELAYED = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
)
_ARG_QKV_ROPE = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
)
_ARG_ATTN_TRANS = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
)
_ARG_ATTN_TRANS_DELAYED = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
)
_ARG_FLASH_ATTN_D64 = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
)
_ARG_WARP_AFFINE = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
)


def _get_launcher(device: torch.device, name: str, arg_types: tuple):
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    cache = getattr(_TLS, "launchers", None)
    if cache is None:
        cache = {}
        _TLS.launchers = cache
    key = (dev_idx, name)
    entry = cache.get(key)
    if entry is None:
        mod = get_module(current_hip_arch(dev_idx))
        fn_ptr = mod.function(name)
        launch_fn = mod._launch
        slots = tuple(tp() for tp in arg_types)
        params = (ctypes.c_void_p * len(slots))(*(ctypes.addressof(s) for s in slots))
        entry = (launch_fn, fn_ptr, slots, params)
        cache[key] = entry
    return entry


def _stream(device: torch.device) -> int:
    return torch.cuda.current_stream(device).cuda_stream


def _ptr(t: Optional[torch.Tensor]) -> int:
    return 0 if t is None else t.data_ptr()


def _zero_u32(device: torch.device, absmax_u32: torch.Tensor, stream: int) -> None:
    launch_fn, fn_ptr, (p0,), params = _get_launcher(device, "zero_u32", _ARG_1P)
    p0.value = absmax_u32.data_ptr()
    rc = launch_fn(fn_ptr, 1, 1, 1, 1, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('zero_u32') failed: {rc}")


def launch_update_delayed_scales_and_zero(
    absmax_cur: torch.Tensor,
    scale_out: torch.Tensor,
    n_sites: int,
) -> None:
    dev = absmax_cur.device
    stream = _stream(dev)
    launch_fn, fn_ptr, (p0, p1, p2), params = _get_launcher(
        dev, "update_delayed_scales_and_zero", _ARG_DELAYED_INIT
    )
    p0.value = absmax_cur.data_ptr()
    p1.value = scale_out.data_ptr()
    p2.value = n_sites
    bx = min(256, max(32, ((n_sites + 31) // 32) * 32))
    rc = launch_fn(fn_ptr, 1, 1, 1, bx, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('update_delayed_scales_and_zero') failed: {rc}")


def launch_absmax_fp16(x: torch.Tensor, absmax_u32: torch.Tensor) -> None:
    dev = x.device
    stream = _stream(dev)
    _zero_u32(dev, absmax_u32, stream)
    n = x.numel()
    blocks = min(512, max(1, (n + 256 * 8 - 1) // (256 * 8)))
    launch_fn, fn_ptr, (p0, p1, p2), params = _get_launcher(dev, "absmax_fp16", _ARG_ABSMAX)
    p0.value = x.data_ptr()
    p1.value = absmax_u32.data_ptr()
    p2.value = n
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('absmax_fp16') failed: {rc}")


def launch_quant_fp16_to_fp8(
    x: torch.Tensor,
    out_fp8: torch.Tensor,
    absmax_u32: torch.Tensor,
    scale_out: torch.Tensor,
    next_absmax_u32: Optional[torch.Tensor] = None,
) -> None:
    dev = x.device
    stream = _stream(dev)
    n = x.numel()
    blocks = min(2048, max(1, (n + 256 * 8 - 1) // (256 * 8)))
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5), params = _get_launcher(
        dev, "quant_fp16_to_fp8_e4m3", _ARG_QUANT
    )
    p0.value = x.data_ptr()
    p1.value = out_fp8.data_ptr()
    p2.value = absmax_u32.data_ptr()
    p3.value = scale_out.data_ptr()
    p4.value = 0 if next_absmax_u32 is None else next_absmax_u32.data_ptr()
    p5.value = n
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('quant_fp16_to_fp8_e4m3') failed: {rc}")


def launch_layernorm_fp16_absmax(
    x: torch.Tensor,
    ln_w: Optional[torch.Tensor],
    ln_b: Optional[torch.Tensor],
    out: torch.Tensor,
    absmax_u32: torch.Tensor,
    eps: float = 1e-6,
    zero_absmax: bool = True,
) -> None:
    dev = x.device
    stream = _stream(dev)
    if zero_absmax:
        _zero_u32(dev, absmax_u32, stream)
    C = x.shape[-1]
    M = x.numel() // C
    if C == 1280:
        blocks = min(512, max(1, (M + 7) >> 3))
        launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7), params = _get_launcher(
            dev, "layernorm_fp16_absmax_c1280", _ARG_LN_WAVE
        )
        p0.value = x.data_ptr()
        p1.value = _ptr(ln_w)
        p2.value = _ptr(ln_b)
        p3.value = out.data_ptr()
        p4.value = absmax_u32.data_ptr()
        p5.value = eps
        p6.value = M
        p7.value = C
        rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel('layernorm_fp16_absmax_c1280') failed: {rc}")
        return

    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6), params = _get_launcher(
        dev, "layernorm_fp16_absmax", _ARG_LN_GEN
    )
    p0.value = x.data_ptr()
    p1.value = _ptr(ln_w)
    p2.value = _ptr(ln_b)
    p3.value = out.data_ptr()
    p4.value = absmax_u32.data_ptr()
    p5.value = eps
    p6.value = C
    rc = launch_fn(fn_ptr, M, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('layernorm_fp16_absmax') failed: {rc}")


def launch_layernorm_fp8_delayed(
    x: torch.Tensor,
    ln_w: Optional[torch.Tensor],
    ln_b: Optional[torch.Tensor],
    out_fp8: torch.Tensor,
    absmax_cur_s: torch.Tensor,
    scale_s: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    dev = x.device
    stream = _stream(dev)
    C = x.shape[-1]
    M = x.numel() // C
    blocks = min(512, max(1, (M + 7) >> 3))
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7, p8), params = _get_launcher(
        dev, "layernorm_fp8_delayed_c1280", _ARG_LN_DELAYED
    )
    p0.value = x.data_ptr()
    p1.value = _ptr(ln_w)
    p2.value = _ptr(ln_b)
    p3.value = out_fp8.data_ptr()
    p4.value = absmax_cur_s.data_ptr()
    p5.value = scale_s.data_ptr()
    p6.value = eps
    p7.value = M
    p8.value = C
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('layernorm_fp8_delayed_c1280') failed: {rc}")


def launch_fused_residual_ls_layernorm_absmax(
    x: torch.Tensor,
    proj_raw: torch.Tensor,
    sw_ratio: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    ls_gamma: Optional[torch.Tensor],
    ln_w: Optional[torch.Tensor],
    ln_b: Optional[torch.Tensor],
    out_norm: torch.Tensor,
    absmax_u32: torch.Tensor,
    eps: float = 1e-6,
    zero_absmax: bool = True,
) -> None:
    dev = x.device
    stream = _stream(dev)
    if zero_absmax:
        _zero_u32(dev, absmax_u32, stream)
    C = x.shape[-1]
    M = x.numel() // C
    if C == 1280:
        blocks = min(512, max(1, (M + 7) >> 3))
        launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11), params = _get_launcher(
            dev, "fused_residual_ls_layernorm_absmax_c1280", _ARG_RES_LN_WAVE
        )
        p0.value = x.data_ptr()
        p1.value = proj_raw.data_ptr()
        p2.value = _ptr(sw_ratio)
        p3.value = _ptr(bias)
        p4.value = _ptr(ls_gamma)
        p5.value = _ptr(ln_w)
        p6.value = _ptr(ln_b)
        p7.value = out_norm.data_ptr()
        p8.value = absmax_u32.data_ptr()
        p9.value = eps
        p10.value = M
        p11.value = C
        rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(
                f"hipModuleLaunchKernel('fused_residual_ls_layernorm_absmax_c1280') failed: {rc}"
            )
        return

    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10), params = _get_launcher(
        dev, "fused_residual_ls_layernorm_absmax", _ARG_RES_LN_GEN
    )
    p0.value = x.data_ptr()
    p1.value = proj_raw.data_ptr()
    p2.value = _ptr(sw_ratio)
    p3.value = _ptr(bias)
    p4.value = _ptr(ls_gamma)
    p5.value = _ptr(ln_w)
    p6.value = _ptr(ln_b)
    p7.value = out_norm.data_ptr()
    p8.value = absmax_u32.data_ptr()
    p9.value = eps
    p10.value = C
    rc = launch_fn(fn_ptr, M, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_residual_ls_layernorm_absmax') failed: {rc}")


def launch_fused_residual_ls_layernorm_fp8_delayed(
    x: torch.Tensor,
    proj_raw: torch.Tensor,
    sw_ratio: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    ls_gamma: Optional[torch.Tensor],
    ln_w: Optional[torch.Tensor],
    ln_b: Optional[torch.Tensor],
    out_fp8: torch.Tensor,
    absmax_cur_s: torch.Tensor,
    scale_s: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    dev = x.device
    stream = _stream(dev)
    C = x.shape[-1]
    M = x.numel() // C
    blocks = min(512, max(1, (M + 7) >> 3))
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12), params = _get_launcher(
        dev, "fused_residual_ls_layernorm_fp8_delayed_c1280", _ARG_RES_LN_DELAYED
    )
    p0.value = x.data_ptr()
    p1.value = proj_raw.data_ptr()
    p2.value = _ptr(sw_ratio)
    p3.value = _ptr(bias)
    p4.value = _ptr(ls_gamma)
    p5.value = _ptr(ln_w)
    p6.value = _ptr(ln_b)
    p7.value = out_fp8.data_ptr()
    p8.value = absmax_cur_s.data_ptr()
    p9.value = scale_s.data_ptr()
    p10.value = eps
    p11.value = M
    p12.value = C
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(
            f"hipModuleLaunchKernel('fused_residual_ls_layernorm_fp8_delayed_c1280') failed: {rc}"
        )


def launch_fused_residual_ls_only(
    x: torch.Tensor,
    proj_raw: torch.Tensor,
    sw_ratio: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    ls_gamma: Optional[torch.Tensor],
) -> None:
    dev = x.device
    stream = _stream(dev)
    C = x.shape[-1]
    total = x.numel()
    if (C & 7) == 0 and (total & 7) == 0:
        blocks = ((total >> 3) + 255) // 256
    else:
        blocks = (total + 255) // 256
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6), params = _get_launcher(
        dev, "fused_residual_ls_only", _ARG_RES_ONLY
    )
    p0.value = x.data_ptr()
    p1.value = proj_raw.data_ptr()
    p2.value = _ptr(sw_ratio)
    p3.value = _ptr(bias)
    p4.value = _ptr(ls_gamma)
    p5.value = total
    p6.value = C
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_residual_ls_only') failed: {rc}")


def launch_fused_swiglu_absmax(
    w12_raw: torch.Tensor,
    sw_ratio: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    out_fp16: torch.Tensor,
    absmax_u32: torch.Tensor,
    zero_absmax: bool = True,
) -> None:
    dev = w12_raw.device
    stream = _stream(dev)
    if zero_absmax:
        _zero_u32(dev, absmax_u32, stream)
    M, H = out_fp16.shape
    blocks = min(512, max(1, M))
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6), params = _get_launcher(
        dev, "fused_swiglu_absmax", _ARG_SWIGLU
    )
    p0.value = w12_raw.data_ptr()
    p1.value = _ptr(sw_ratio)
    p2.value = _ptr(bias)
    p3.value = out_fp16.data_ptr()
    p4.value = absmax_u32.data_ptr()
    p5.value = M
    p6.value = H
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_swiglu_absmax') failed: {rc}")


def launch_fused_swiglu_fp8_delayed(
    w12_raw: torch.Tensor,
    sw_ratio: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    out_fp8: torch.Tensor,
    absmax_cur_s: torch.Tensor,
    scale_s: torch.Tensor,
) -> None:
    dev = w12_raw.device
    stream = _stream(dev)
    M, H = out_fp8.shape
    blocks = min(512, max(1, M))
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7), params = _get_launcher(
        dev, "fused_swiglu_fp8_delayed", _ARG_SWIGLU_DELAYED
    )
    p0.value = w12_raw.data_ptr()
    p1.value = _ptr(sw_ratio)
    p2.value = _ptr(bias)
    p3.value = out_fp8.data_ptr()
    p4.value = absmax_cur_s.data_ptr()
    p5.value = scale_s.data_ptr()
    p6.value = M
    p7.value = H
    rc = launch_fn(fn_ptr, blocks, 1, 1, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_swiglu_fp8_delayed') failed: {rc}")


def launch_fused_qkv_rope_fp16(
    qkv_raw: torch.Tensor,
    sw_ratio: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    cos: Optional[torch.Tensor],
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    B: int,
    N: int,
    H: int,
    D: int,
    prefix: int,
) -> None:
    dev = qkv_raw.device
    stream = _stream(dev)
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12), params = _get_launcher(
        dev, "fused_qkv_rope_fp16", _ARG_QKV_ROPE
    )
    p0.value = qkv_raw.data_ptr()
    p1.value = _ptr(sw_ratio)
    p2.value = _ptr(bias)
    p3.value = _ptr(sin)
    p4.value = _ptr(cos)
    p5.value = q_out.data_ptr()
    p6.value = k_out.data_ptr()
    p7.value = v_out.data_ptr()
    p8.value = B
    p9.value = N
    p10.value = H
    p11.value = D
    p12.value = prefix
    if (D & 7) == 0:
        bx = D >> 3
        heads_per_blk = min(H, 16) if bx <= 8 else 2
        grid_h = (H + heads_per_blk - 1) // heads_per_blk
        rc = launch_fn(fn_ptr, N, B, grid_h, bx, heads_per_blk, 1, 0, stream, params, None)
    else:
        heads_per_blk = 4 if D <= 128 else 2
        grid_h = (H + heads_per_blk - 1) // heads_per_blk
        rc = launch_fn(fn_ptr, N, B, grid_h, D // 2, heads_per_blk, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_qkv_rope_fp16') failed: {rc}")


def launch_fused_attn_out_transpose_absmax(
    attn_in: torch.Tensor,
    out_flat: torch.Tensor,
    absmax_u32: torch.Tensor,
    zero_absmax: bool = True,
) -> None:
    dev = attn_in.device
    stream = _stream(dev)
    if zero_absmax:
        _zero_u32(dev, absmax_u32, stream)
    B, H, N, D = attn_in.shape
    grid_n = max(1, min(N, 512 // max(1, B)))
    if (D & 7) == 0:
        c8 = H * (D >> 3)
        bx = min(256, max(32, ((c8 + 31) // 32) * 32))
    else:
        bx = 256
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6), params = _get_launcher(
        dev, "fused_attn_out_transpose_absmax", _ARG_ATTN_TRANS
    )
    p0.value = attn_in.data_ptr()
    p1.value = out_flat.data_ptr()
    p2.value = absmax_u32.data_ptr()
    p3.value = B
    p4.value = H
    p5.value = N
    p6.value = D
    rc = launch_fn(fn_ptr, grid_n, B, 1, bx, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_attn_out_transpose_absmax') failed: {rc}")


def launch_fused_attn_out_transpose_fp8_delayed(
    attn_in: torch.Tensor,
    out_fp8: torch.Tensor,
    absmax_cur_s: torch.Tensor,
    scale_s: torch.Tensor,
) -> None:
    dev = attn_in.device
    stream = _stream(dev)
    B, H, N, D = attn_in.shape
    grid_n = max(1, min(N, 512 // max(1, B)))
    if (D & 7) == 0:
        c8 = H * (D >> 3)
        bx = min(256, max(32, ((c8 + 31) // 32) * 32))
    else:
        bx = 256
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7), params = _get_launcher(
        dev, "fused_attn_out_transpose_fp8_delayed", _ARG_ATTN_TRANS_DELAYED
    )
    p0.value = attn_in.data_ptr()
    p1.value = out_fp8.data_ptr()
    p2.value = absmax_cur_s.data_ptr()
    p3.value = scale_s.data_ptr()
    p4.value = B
    p5.value = H
    p6.value = N
    p7.value = D
    rc = launch_fn(fn_ptr, grid_n, B, 1, bx, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(
            f"hipModuleLaunchKernel('fused_attn_out_transpose_fp8_delayed') failed: {rc}"
        )


def launch_flash_attn_wmma_f16_d64_absmax(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_flat: torch.Tensor,
    absmax_u32: torch.Tensor,
    zero_absmax: bool = True,
) -> None:
    dev = q.device
    stream = _stream(dev)
    if zero_absmax:
        _zero_u32(dev, absmax_u32, stream)
    B, H, N, _ = q.shape
    grid_q = (N + 127) >> 7
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7), params = _get_launcher(
        dev, "flash_attn_wmma_f16_d64_absmax", _ARG_FLASH_ATTN_D64
    )
    p0.value = q.data_ptr()
    p1.value = k.data_ptr()
    p2.value = v.data_ptr()
    p3.value = out_flat.data_ptr()
    p4.value = absmax_u32.data_ptr()
    p5.value = N
    p6.value = H
    p7.value = 0.18033688011112042  # (1.0 / sqrt(64)) * log2(e)
    rc = launch_fn(fn_ptr, grid_q, H, B, 256, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(
            f"hipModuleLaunchKernel('flash_attn_wmma_f16_d64_absmax') failed: {rc}"
        )


def launch_fused_warp_affine_rgb_fp32(
    frames: torch.Tensor,
    crop_frame_idx: torch.Tensor,
    flip: Optional[torch.Tensor],
    inv_mats: torch.Tensor,
    out_crops: torch.Tensor,
) -> None:
    n_crops, _, out_h, out_w = out_crops.shape
    if n_crops == 0 or out_h == 0 or out_w == 0:
        return
    dev = frames.device
    stream = _stream(dev)
    _, src_h, src_w, _ = frames.shape
    grid_x = (out_w + 31) >> 5
    grid_y = (out_h + 31) >> 5
    launch_fn, fn_ptr, (p0, p1, p2, p3, p4, p5, p6, p7, p8), params = _get_launcher(
        dev, "fused_warp_affine_rgb_fp32", _ARG_WARP_AFFINE
    )
    p0.value = frames.data_ptr()
    p1.value = crop_frame_idx.data_ptr()
    p2.value = _ptr(flip)
    p3.value = inv_mats.data_ptr()
    p4.value = out_crops.data_ptr()
    p5.value = src_h
    p6.value = src_w
    p7.value = out_h
    p8.value = out_w
    rc = launch_fn(fn_ptr, grid_x, grid_y, n_crops, 32, 8, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel('fused_warp_affine_rgb_fp32') failed: {rc}")
