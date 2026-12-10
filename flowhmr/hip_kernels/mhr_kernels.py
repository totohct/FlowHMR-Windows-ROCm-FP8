"""Pure HIP device kernels for sparse MHR forward pass and MHRHead parameter decoding."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from typing import Optional

import torch

from .runtime import HipKernelModule, current_hip_arch, hip_kernels_enabled


_KERNEL_SOURCE = r"""
__device__ __forceinline__ void batch_xyz_from_6d(
    const float* __restrict__ p6,
    float* __restrict__ out3
) {
    float x0 = p6[0], x1 = p6[1], x2 = p6[2];
    float y0 = p6[3], y1 = p6[4], y2 = p6[5];

    float nx = rsqrtf(fmaxf(x0 * x0 + x1 * x1 + x2 * x2, 1e-24f));
    x0 *= nx; x1 *= nx; x2 *= nx;

    // z = normalize(cross(x, y_raw))
    float z0 = x1 * y2 - x2 * y1;
    float z1 = x2 * y0 - x0 * y2;
    float z2 = x0 * y1 - x1 * y0;
    float nz = rsqrtf(fmaxf(z0 * z0 + z1 * z1 + z2 * z2, 1e-24f));
    z0 *= nz; z1 *= nz; z2 *= nz;

    // y = cross(z, x)
    float yy0 = z1 * x2 - z2 * x1;
    float yy1 = z2 * x0 - z0 * x2;
    float yy2 = z0 * x1 - z1 * x0;

    // Matrix columns are [x, yy, z]
    // m00=x0, m10=x1, m20=x2, m01=yy0, m11=yy1, m21=yy2, m02=z0, m12=z1, m22=z2
    float sy = sqrtf(x0 * x0 + x1 * x1);
    if (sy >= 1e-6f) {
        out3[0] = atan2f(yy2, z2);
        out3[1] = atan2f(-x2, sy);
        out3[2] = atan2f(x1, x0);
    } else {
        out3[0] = atan2f(-z1, yy1);
        out3[1] = atan2f(-x2, sy);
        out3[2] = 0.0f;
    }
}

__device__ __forceinline__ void euler_xyz_to_rotmat(
    float rx, float ry, float rz, float R[9]
) {
    // Extrinsic XYZ: Rz(rz) * Ry(ry) * Rx(rx)
    float cx = cosf(rx), sx = sinf(rx);
    float cy = cosf(ry), sy = sinf(ry);
    float cz = cosf(rz), sz = sinf(rz);
    R[0] = cy * cz;
    R[1] = cz * sx * sy - cx * sz;
    R[2] = cx * cz * sy + sx * sz;
    R[3] = cy * sz;
    R[4] = cx * cz + sx * sy * sz;
    R[5] = -cz * sx + cx * sy * sz;
    R[6] = -sy;
    R[7] = cy * sx;
    R[8] = cx * cy;
}

__device__ __forceinline__ void rotmat_to_euler_xyz(
    const float R[9], float out[3]
) {
    // Matches roma.rotmat_to_euler("xyz", R) -> (rx, ry, rz)
    float sy = -R[6];
    if (fabsf(sy) < 1.0f - 1e-6f) {
        out[0] = atan2f(R[7], R[8]);
        out[1] = asinf(fminf(fmaxf(sy, -1.0f), 1.0f));
        out[2] = atan2f(R[3], R[0]);
    } else {
        out[1] = copysignf(1.5707963267948966f, sy);
        out[0] = atan2f(-R[5], R[4]);
        out[2] = 0.0f;
    }
}

// 1. Decode MHRHead continuous pred -> global_rot_euler (B, 3) + body_pose_euler (B, 133)
extern "C" __global__ void mhr_decode_head_pred_body(
    const float* __restrict__ pred,
    const int* __restrict__ body_3dof_out_idxs,
    const int* __restrict__ body_1dof_out_idxs,
    const int* __restrict__ body_trans_out_idxs,
    const unsigned char* __restrict__ hand_or_jaw_zero_mask,
    float* __restrict__ global_rot_euler,
    float* __restrict__ body_pose_euler,
    int pred_stride
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* p = pred + (size_t)b * pred_stride;
    float* out_bp = body_pose_euler + (size_t)b * 133;

    // Zero body_pose_euler first (133 elements, blockDim.x == 160 >= 133)
    if (tid < 133) {
        out_bp[tid] = 0.0f;
    }
    __syncthreads();

    if (tid < 23) {
        // 23 x 3-DoF rotations starting at pred[6]
        float e[3];
        batch_xyz_from_6d(p + 6 + tid * 6, e);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int idx = body_3dof_out_idxs[tid * 3 + k];
            if (!hand_or_jaw_zero_mask[idx]) {
                out_bp[idx] = e[k];
            }
        }
    } else if (tid < 23 + 58) {
        // 58 x 1-DoF rotations starting at pred[6 + 138]
        int i1 = tid - 23;
        int idx = body_1dof_out_idxs[i1];
        if (!hand_or_jaw_zero_mask[idx]) {
            const float* sc = p + 6 + 138 + i1 * 2;
            out_bp[idx] = atan2f(sc[0], sc[1]);
        }
    } else if (tid < 23 + 58 + 6) {
        // 6 x translation params starting at pred[6 + 138 + 116]
        int it = tid - (23 + 58);
        int idx = body_trans_out_idxs[it];
        if (!hand_or_jaw_zero_mask[idx]) {
            out_bp[idx] = p[6 + 138 + 116 + it];
        }
    } else if (tid == 127) {
        // global_rot_6d -> rotmat -> ZYX euler (reshape(2, 3) -> columns a1=p[0..2], a2=p[3..5])
        float a1x = p[0], a1y = p[1], a1z = p[2];
        float a2x = p[3], a2y = p[4], a2z = p[5];
        float n1 = rsqrtf(fmaxf(a1x * a1x + a1y * a1y + a1z * a1z, 1e-24f));
        float b1x = a1x * n1, b1y = a1y * n1, b1z = a1z * n1;
        float dot = b1x * a2x + b1y * a2y + b1z * a2z;
        float u2x = a2x - dot * b1x;
        float u2y = a2y - dot * b1y;
        float u2z = a2z - dot * b1z;
        float n2 = rsqrtf(fmaxf(u2x * u2x + u2y * u2y + u2z * u2z, 1e-24f));
        float b2x = u2x * n2, b2y = u2y * n2, b2z = u2z * n2;
        float b3x = b1y * b2z - b1z * b2y;
        float b3y = b1z * b2x - b1x * b2z;
        float b3z = b1x * b2y - b1y * b2x;
        // R columns are (b1, b2, b3): R[0]=b1x, R[1]=b2x, R[2]=b3x, R[3]=b1y, R[4]=b2y, R[5]=b3y, R[6]=b1z, R[7]=b2z, R[8]=b3z
        float R[9] = {b1x, b2x, b3x, b1y, b2y, b3y, b1z, b2z, b3z};
        float xyz[3];
        rotmat_to_euler_xyz(R, xyz);
        float* gr = global_rot_euler + (size_t)b * 3;
        // ZYX is reversed order of xyz
        gr[0] = xyz[2];
        gr[1] = xyz[1];
        gr[2] = xyz[0];
    }
}

// 2. Prepare MHR model_params (B, 204) for both body and hand modes
extern "C" __global__ void mhr_prepare_model_params(
    const float* __restrict__ global_trans,
    const float* __restrict__ global_rot,
    const float* __restrict__ body_pose,
    const float* __restrict__ hand_cont_lr,
    const float* __restrict__ scales,
    const int* __restrict__ hand_cont_3dof_src,
    const int* __restrict__ hand_mp_3dof_dst,
    const int* __restrict__ hand_cont_1dof_src,
    const int* __restrict__ hand_mp_1dof_dst,
    const int* __restrict__ hand_joint_idxs_left,
    const int* __restrict__ hand_joint_idxs_right,
    const unsigned char* __restrict__ nonhand_zero_mask,
    const float* __restrict__ local_to_world_wrist,
    const float* __restrict__ delta_wrist,
    const float* __restrict__ root_coords,
    float* __restrict__ model_params,
    int body_stride,
    int enable_hand_model
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float sh_hand_left[27];
    __shared__ float sh_hand_right[27];
    __shared__ float sh_gt_gr[6];

    if (tid == 0) {
        const float* gt = global_trans + (size_t)b * 3;
        const float* gr = global_rot + (size_t)b * 3;
        if (enable_hand_model) {
            float R_ori[9];
            euler_xyz_to_rotmat(gr[0], gr[1], gr[2], R_ori);
            float R_new[9];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    R_new[r * 3 + c] =
                        R_ori[r * 3 + 0] * local_to_world_wrist[0 * 3 + c] +
                        R_ori[r * 3 + 1] * local_to_world_wrist[1 * 3 + c] +
                        R_ori[r * 3 + 2] * local_to_world_wrist[2 * 3 + c];
                }
            }
            float gr_new[3];
            rotmat_to_euler_xyz(R_new, gr_new);
            float R_fin[9];
            euler_xyz_to_rotmat(gr_new[0], gr_new[1], gr_new[2], R_fin);
            float dw0 = delta_wrist[0], dw1 = delta_wrist[1], dw2 = delta_wrist[2];
            sh_gt_gr[0] = -(R_fin[0] * dw0 + R_fin[1] * dw1 + R_fin[2] * dw2 + root_coords[0]) + gt[0];
            sh_gt_gr[1] = -(R_fin[3] * dw0 + R_fin[4] * dw1 + R_fin[5] * dw2 + root_coords[1]) + gt[1];
            sh_gt_gr[2] = -(R_fin[6] * dw0 + R_fin[7] * dw1 + R_fin[8] * dw2 + root_coords[2]) + gt[2];
            sh_gt_gr[3] = gr_new[0];
            sh_gt_gr[4] = gr_new[1];
            sh_gt_gr[5] = gr_new[2];
        } else {
            sh_gt_gr[0] = gt[0]; sh_gt_gr[1] = gt[1]; sh_gt_gr[2] = gt[2];
            sh_gt_gr[3] = gr[0]; sh_gt_gr[4] = gr[1]; sh_gt_gr[5] = gr[2];
        }
    }

    if (hand_cont_lr != nullptr) {
        // 5 3-DoFs + 12 1-DoFs for left (b) and right (B + b)
        int B = gridDim.x;
        const float* hc_l = hand_cont_lr + (size_t)b * 54;
        const float* hc_r = hand_cont_lr + (size_t)(B + b) * 54;
        if (tid < 5) {
            float p6[6];
            #pragma unroll
            for (int k = 0; k < 6; ++k) p6[k] = hc_l[hand_cont_3dof_src[tid * 6 + k]];
            float e[3];
            batch_xyz_from_6d(p6, e);
            #pragma unroll
            for (int k = 0; k < 3; ++k) sh_hand_left[hand_mp_3dof_dst[tid * 3 + k]] = e[k];
        } else if (tid < 10) {
            int t = tid - 5;
            float p6[6];
            #pragma unroll
            for (int k = 0; k < 6; ++k) p6[k] = hc_r[hand_cont_3dof_src[t * 6 + k]];
            float e[3];
            batch_xyz_from_6d(p6, e);
            #pragma unroll
            for (int k = 0; k < 3; ++k) sh_hand_right[hand_mp_3dof_dst[t * 3 + k]] = e[k];
        } else if (tid < 22) {
            int t = tid - 10;
            float s = hc_l[hand_cont_1dof_src[t * 2 + 0]];
            float c = hc_l[hand_cont_1dof_src[t * 2 + 1]];
            sh_hand_left[hand_mp_1dof_dst[t]] = atan2f(s, c);
        } else if (tid < 34) {
            int t = tid - 22;
            float s = hc_r[hand_cont_1dof_src[t * 2 + 0]];
            float c = hc_r[hand_cont_1dof_src[t * 2 + 1]];
            sh_hand_right[hand_mp_1dof_dst[t]] = atan2f(s, c);
        }
    }
    __syncthreads();

    if (tid < 204) {
        float val = 0.0f;
        if (!enable_hand_model || !nonhand_zero_mask[tid]) {
            if (tid < 3) {
                val = sh_gt_gr[tid] * 10.0f;
            } else if (tid < 6) {
                val = sh_gt_gr[tid];
            } else if (tid < 136) {
                val = body_pose[(size_t)b * body_stride + (tid - 6)];
            } else {
                val = scales[(size_t)b * 68 + (tid - 136)];
            }
        }
        model_params[(size_t)b * 204 + tid] = val;
    }
    __syncthreads();

    // Scatter hand poses into full_pose_params (and mask nonhand if hand mode)
    if (hand_cont_lr != nullptr && tid < 27) {
        int idx_l = hand_joint_idxs_left[tid];
        if (!enable_hand_model || !nonhand_zero_mask[idx_l]) {
            model_params[(size_t)b * 204 + idx_l] = sh_hand_left[tid];
        }
        int idx_r = hand_joint_idxs_right[tid];
        if (!enable_hand_model || !nonhand_zero_mask[idx_r]) {
            model_params[(size_t)b * 204 + idx_r] = sh_hand_right[tid];
        }
    }
}

// 3. Joint parameters (B, 127, 7) -> global skeleton state (B, 127, 8)
//    + optional pose_correctives features (B, 125, 6)
//    + optional t_skin (B, 127, 3, 4)
extern "C" __global__ void mhr_joint_to_skel_and_pose_feats(
    const float* __restrict__ joint_params,
    const float* __restrict__ joint_trans_offsets,
    const float* __restrict__ joint_prerotations,
    const int* __restrict__ joint_parents,
    const int* __restrict__ joint_depths,
    const float* __restrict__ inv_bind_mat_3x4,
    float* __restrict__ skel_state_out,
    float* __restrict__ pose_feats_out,
    float* __restrict__ t_skin_out,
    int max_depth
) {
    int b = blockIdx.x;
    int j = threadIdx.x;

    __shared__ float sh_t[128 * 3];
    __shared__ float sh_q[128 * 4];
    __shared__ float sh_s[128];

    float lt0 = 0.0f, lt1 = 0.0f, lt2 = 0.0f;
    float lq0 = 0.0f, lq1 = 0.0f, lq2 = 0.0f, lq3 = 1.0f;
    float ls = 1.0f;
    int parent = -1;
    int depth = -1;

    if (j < 127) {
        const float* jp = joint_params + ((size_t)b * 127 + j) * 7;
        const float* toff = joint_trans_offsets + j * 3;
        const float* pq = joint_prerotations + j * 4;
        parent = joint_parents[j];
        depth = joint_depths[j];

        lt0 = jp[0] + toff[0];
        lt1 = jp[1] + toff[1];
        lt2 = jp[2] + toff[2];

        float rx = jp[3], ry = jp[4], rz = jp[5];
        // Pose correctives features (batch6DFromXYZ - I for j >= 2)
        if (pose_feats_out != nullptr && j >= 2) {
            float cx = cosf(rx), sx = sinf(rx);
            float cy = cosf(ry), sy = sinf(ry);
            float cz = cosf(rz), sz = sinf(rz);
            float* pf = pose_feats_out + ((size_t)b * 125 + (j - 2)) * 6;
            pf[0] = cy * cz - 1.0f;
            pf[1] = cy * sz;
            pf[2] = -sy;
            pf[3] = -cx * sz + sx * sy * cz;
            pf[4] = cx * cz + sx * sy * sz - 1.0f;
            pf[5] = sx * cy;
        }

        // euler_xyz_to_quaternion (half-angles)
        float hx = rx * 0.5f, hy = ry * 0.5f, hz = rz * 0.5f;
        float chx = cosf(hx), shx = sinf(hx);
        float chy = cosf(hy), shy = sinf(hy);
        float chz = cosf(hz), shz = sinf(hz);
        float eqx = shx * chy * chz - chx * shy * shz;
        float eqy = chx * shy * chz + shx * chy * shz;
        float eqz = chx * chy * shz - shx * shy * chz;
        float eqw = chx * chy * chz + shx * shy * shz;

        // multiply_assume_normalized(prerot, q_euler)
        float px = pq[0], py = pq[1], pz = pq[2], pw = pq[3];
        lq0 = pw * eqx + px * eqw + py * eqz - pz * eqy;
        lq1 = pw * eqy - px * eqz + py * eqw + pz * eqx;
        lq2 = pw * eqz + px * eqy - py * eqx + pz * eqw;
        lq3 = pw * eqw - px * eqx - py * eqy - pz * eqz;

        ls = exp2f(jp[6]);

        if (depth == 0) {
            sh_t[j * 3 + 0] = lt0; sh_t[j * 3 + 1] = lt1; sh_t[j * 3 + 2] = lt2;
            sh_q[j * 4 + 0] = lq0; sh_q[j * 4 + 1] = lq1; sh_q[j * 4 + 2] = lq2; sh_q[j * 4 + 3] = lq3;
            sh_s[j] = ls;
        }
    }
    __syncthreads();

    for (int d = 1; d <= max_depth; ++d) {
        if (j < 127 && depth == d) {
            float pt0 = sh_t[parent * 3 + 0];
            float pt1 = sh_t[parent * 3 + 1];
            float pt2 = sh_t[parent * 3 + 2];
            float pq0 = sh_q[parent * 4 + 0];
            float pq1 = sh_q[parent * 4 + 1];
            float pq2 = sh_q[parent * 4 + 2];
            float pq3 = sh_q[parent * 4 + 3];
            float ps = sh_s[parent];

            // Rotate lt by pq: t = 2 * cross(pq.xyz, lt); gt = pt + ps * (lt + pq.w * t + cross(pq.xyz, t))
            float c0 = 2.0f * (pq1 * lt2 - pq2 * lt1);
            float c1 = 2.0f * (pq2 * lt0 - pq0 * lt2);
            float c2 = 2.0f * (pq0 * lt1 - pq1 * lt0);
            float rx = lt0 + pq3 * c0 + (pq1 * c2 - pq2 * c1);
            float ry = lt1 + pq3 * c1 + (pq2 * c0 - pq0 * c2);
            float rz = lt2 + pq3 * c2 + (pq0 * c1 - pq1 * c0);

            sh_t[j * 3 + 0] = pt0 + ps * rx;
            sh_t[j * 3 + 1] = pt1 + ps * ry;
            sh_t[j * 3 + 2] = pt2 + ps * rz;

            float gq0 = pq3 * lq0 + pq0 * lq3 + pq1 * lq2 - pq2 * lq1;
            float gq1 = pq3 * lq1 - pq0 * lq2 + pq1 * lq3 + pq2 * lq0;
            float gq2 = pq3 * lq2 + pq0 * lq1 - pq1 * lq0 + pq2 * lq3;
            float gq3 = pq3 * lq3 - pq0 * lq0 - pq1 * lq1 - pq2 * lq2;
            float invn = rsqrtf(fmaxf(gq0 * gq0 + gq1 * gq1 + gq2 * gq2 + gq3 * gq3, 1e-24f));
            sh_q[j * 4 + 0] = gq0 * invn;
            sh_q[j * 4 + 1] = gq1 * invn;
            sh_q[j * 4 + 2] = gq2 * invn;
            sh_q[j * 4 + 3] = gq3 * invn;
            sh_s[j] = ps * ls;
        }
        __syncthreads();
    }

    if (j < 127) {
        float gt0 = sh_t[j * 3 + 0], gt1 = sh_t[j * 3 + 1], gt2 = sh_t[j * 3 + 2];
        float qx = sh_q[j * 4 + 0], qy = sh_q[j * 4 + 1], qz = sh_q[j * 4 + 2], qw = sh_q[j * 4 + 3];
        float gs = sh_s[j];

        float* out_s = skel_state_out + ((size_t)b * 127 + j) * 8;
        out_s[0] = gt0; out_s[1] = gt1; out_s[2] = gt2;
        out_s[3] = qx;  out_s[4] = qy;  out_s[5] = qz; out_s[6] = qw;
        out_s[7] = gs;

        if (t_skin_out != nullptr) {
            // Convert unit quaternion (xyzw) to scaled 3x3 rotation matrix
            float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
            float xx = qx * x2, xy = qx * y2, xz = qx * z2;
            float yy = qy * y2, yz = qy * z2, zz = qz * z2;
            float wx = qw * x2, wy = qw * y2, wz = qw * z2;

            float a00 = (1.0f - (yy + zz)) * gs, a01 = (xy - wz) * gs,          a02 = (xz + wy) * gs;
            float a10 = (xy + wz) * gs,          a11 = (1.0f - (xx + zz)) * gs, a12 = (yz - wx) * gs;
            float a20 = (xz - wy) * gs,          a21 = (yz + wx) * gs,          a22 = (1.0f - (xx + yy)) * gs;

            const float* ib = inv_bind_mat_3x4 + j * 12;
            float* ts = t_skin_out + ((size_t)b * 127 + j) * 12;

            ts[0]  = a00 * ib[0] + a01 * ib[4] + a02 * ib[8];
            ts[1]  = a00 * ib[1] + a01 * ib[5] + a02 * ib[9];
            ts[2]  = a00 * ib[2] + a01 * ib[6] + a02 * ib[10];
            ts[3]  = a00 * ib[3] + a01 * ib[7] + a02 * ib[11] + gt0;

            ts[4]  = a10 * ib[0] + a11 * ib[4] + a12 * ib[8];
            ts[5]  = a10 * ib[1] + a11 * ib[5] + a12 * ib[9];
            ts[6]  = a10 * ib[2] + a11 * ib[6] + a12 * ib[10];
            ts[7]  = a10 * ib[3] + a11 * ib[7] + a12 * ib[11] + gt1;

            ts[8]  = a20 * ib[0] + a21 * ib[4] + a22 * ib[8];
            ts[9]  = a20 * ib[1] + a21 * ib[5] + a22 * ib[9];
            ts[10] = a20 * ib[2] + a21 * ib[6] + a22 * ib[10];
            ts[11] = a20 * ib[3] + a21 * ib[7] + a22 * ib[11] + gt2;
        }
    }
}

// 4. Sparse 468-vertex Linear Blend Skinning using CSR per active vertex
extern "C" __global__ void mhr_sparse_lbs(
    const float* __restrict__ unposed,
    const float* __restrict__ t_skin,
    const int* __restrict__ csr_ptr,
    const int* __restrict__ j_sub,
    const float* __restrict__ w_sub,
    float* __restrict__ out_verts,
    int n_verts,
    float out_scale
) {
    int b = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_verts) return;

    const float* up = unposed + ((size_t)b * n_verts + k) * 3;
    float px = up[0], py = up[1], pz = up[2];
    const float* ts_b = t_skin + (size_t)b * 127 * 12;

    int start = csr_ptr[k];
    int end = csr_ptr[k + 1];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int e = start; e < end; ++e) {
        int j = j_sub[e];
        float w = w_sub[e];
        const float* m = ts_b + j * 12;
        ax += w * (m[0] * px + m[1] * py + m[2] * pz + m[3]);
        ay += w * (m[4] * px + m[5] * py + m[6] * pz + m[7]);
        az += w * (m[8] * px + m[9] * py + m[10] * pz + m[11]);
    }
    float* dst = out_verts + ((size_t)b * n_verts + k) * 3;
    dst[0] = ax * out_scale;
    dst[1] = ay * out_scale;
    dst[2] = az * out_scale;
}
"""


@lru_cache(maxsize=4)
def get_module(arch: str) -> HipKernelModule:
    return HipKernelModule(_KERNEL_SOURCE, arch)


def _stream(device) -> int:
    return torch.cuda.current_stream(device).cuda_stream


def _ptr(t: Optional[torch.Tensor]) -> int:
    return 0 if t is None else t.data_ptr()


def mhr_hip_available(device) -> bool:
    return device is not None and torch.device(device).type == "cuda" and hip_kernels_enabled(device)


def launch_mhr_decode_head_pred_body(
    pred: torch.Tensor,
    body_3dof_out_idxs: torch.Tensor,
    body_1dof_out_idxs: torch.Tensor,
    body_trans_out_idxs: torch.Tensor,
    hand_or_jaw_zero_mask: torch.Tensor,
    global_rot_euler: torch.Tensor,
    body_pose_euler: torch.Tensor,
) -> None:
    B, pred_stride = pred.shape
    mod = get_module(current_hip_arch(pred.device))
    stream = _stream(pred.device)
    p0 = ctypes.c_void_p(pred.data_ptr())
    p1 = ctypes.c_void_p(body_3dof_out_idxs.data_ptr())
    p2 = ctypes.c_void_p(body_1dof_out_idxs.data_ptr())
    p3 = ctypes.c_void_p(body_trans_out_idxs.data_ptr())
    p4 = ctypes.c_void_p(hand_or_jaw_zero_mask.data_ptr())
    p5 = ctypes.c_void_p(global_rot_euler.data_ptr())
    p6 = ctypes.c_void_p(body_pose_euler.data_ptr())
    p7 = ctypes.c_int(pred_stride)
    params = (ctypes.c_void_p * 8)(
        ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
        ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
    )
    mod.launch("mhr_decode_head_pred_body", (B, 1, 1), (160, 1, 1), stream, params)


def launch_mhr_prepare_model_params(
    global_trans: torch.Tensor,
    global_rot: torch.Tensor,
    body_pose: torch.Tensor,
    hand_cont_lr: Optional[torch.Tensor],
    scales: torch.Tensor,
    hand_cont_3dof_src: torch.Tensor,
    hand_mp_3dof_dst: torch.Tensor,
    hand_cont_1dof_src: torch.Tensor,
    hand_mp_1dof_dst: torch.Tensor,
    hand_joint_idxs_left: torch.Tensor,
    hand_joint_idxs_right: torch.Tensor,
    nonhand_zero_mask: torch.Tensor,
    local_to_world_wrist: Optional[torch.Tensor],
    delta_wrist: Optional[torch.Tensor],
    root_coords: Optional[torch.Tensor],
    model_params: torch.Tensor,
    enable_hand_model: bool,
) -> None:
    B = global_trans.shape[0]
    body_stride = body_pose.shape[1]
    mod = get_module(current_hip_arch(model_params.device))
    stream = _stream(model_params.device)
    p0 = ctypes.c_void_p(global_trans.data_ptr())
    p1 = ctypes.c_void_p(global_rot.data_ptr())
    p2 = ctypes.c_void_p(body_pose.data_ptr())
    p3 = ctypes.c_void_p(_ptr(hand_cont_lr))
    p4 = ctypes.c_void_p(scales.data_ptr())
    p5 = ctypes.c_void_p(hand_cont_3dof_src.data_ptr())
    p6 = ctypes.c_void_p(hand_mp_3dof_dst.data_ptr())
    p7 = ctypes.c_void_p(hand_cont_1dof_src.data_ptr())
    p8 = ctypes.c_void_p(hand_mp_1dof_dst.data_ptr())
    p9 = ctypes.c_void_p(hand_joint_idxs_left.data_ptr())
    p10 = ctypes.c_void_p(hand_joint_idxs_right.data_ptr())
    p11 = ctypes.c_void_p(nonhand_zero_mask.data_ptr())
    p12 = ctypes.c_void_p(_ptr(local_to_world_wrist))
    p13 = ctypes.c_void_p(_ptr(delta_wrist))
    p14 = ctypes.c_void_p(_ptr(root_coords))
    p15 = ctypes.c_void_p(model_params.data_ptr())
    p16 = ctypes.c_int(body_stride)
    p17 = ctypes.c_int(1 if enable_hand_model else 0)
    params = (ctypes.c_void_p * 18)(
        ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
        ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
        ctypes.addressof(p8), ctypes.addressof(p9), ctypes.addressof(p10), ctypes.addressof(p11),
        ctypes.addressof(p12), ctypes.addressof(p13), ctypes.addressof(p14), ctypes.addressof(p15),
        ctypes.addressof(p16), ctypes.addressof(p17),
    )
    mod.launch("mhr_prepare_model_params", (B, 1, 1), (256, 1, 1), stream, params)


def launch_mhr_joint_to_skel_and_pose_feats(
    joint_params: torch.Tensor,
    joint_trans_offsets: torch.Tensor,
    joint_prerotations: torch.Tensor,
    joint_parents: torch.Tensor,
    joint_depths: torch.Tensor,
    inv_bind_mat_3x4: Optional[torch.Tensor],
    skel_state_out: torch.Tensor,
    pose_feats_out: Optional[torch.Tensor],
    t_skin_out: Optional[torch.Tensor],
    max_depth: int,
) -> None:
    B = joint_params.shape[0]
    mod = get_module(current_hip_arch(joint_params.device))
    stream = _stream(joint_params.device)
    p0 = ctypes.c_void_p(joint_params.data_ptr())
    p1 = ctypes.c_void_p(joint_trans_offsets.data_ptr())
    p2 = ctypes.c_void_p(joint_prerotations.data_ptr())
    p3 = ctypes.c_void_p(joint_parents.data_ptr())
    p4 = ctypes.c_void_p(joint_depths.data_ptr())
    p5 = ctypes.c_void_p(_ptr(inv_bind_mat_3x4))
    p6 = ctypes.c_void_p(skel_state_out.data_ptr())
    p7 = ctypes.c_void_p(_ptr(pose_feats_out))
    p8 = ctypes.c_void_p(_ptr(t_skin_out))
    p9 = ctypes.c_int(max_depth)
    params = (ctypes.c_void_p * 10)(
        ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
        ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
        ctypes.addressof(p8), ctypes.addressof(p9),
    )
    mod.launch("mhr_joint_to_skel_and_pose_feats", (B, 1, 1), (128, 1, 1), stream, params)


def launch_mhr_sparse_lbs(
    unposed: torch.Tensor,
    t_skin: torch.Tensor,
    csr_ptr: torch.Tensor,
    j_sub: torch.Tensor,
    w_sub: torch.Tensor,
    out_verts: torch.Tensor,
    out_scale: float = 0.01,
) -> None:
    B, n_verts, _ = unposed.shape
    mod = get_module(current_hip_arch(unposed.device))
    stream = _stream(unposed.device)
    grid_x = (n_verts + 255) // 256
    p0 = ctypes.c_void_p(unposed.data_ptr())
    p1 = ctypes.c_void_p(t_skin.data_ptr())
    p2 = ctypes.c_void_p(csr_ptr.data_ptr())
    p3 = ctypes.c_void_p(j_sub.data_ptr())
    p4 = ctypes.c_void_p(w_sub.data_ptr())
    p5 = ctypes.c_void_p(out_verts.data_ptr())
    p6 = ctypes.c_int(n_verts)
    p7 = ctypes.c_float(out_scale)
    params = (ctypes.c_void_p * 8)(
        ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
        ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
    )
    mod.launch("mhr_sparse_lbs", (grid_x, B, 1), (256, 1, 1), stream, params)
