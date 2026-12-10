"""Avoid unused SAM outputs on the unmasked FlowHMR feature path."""

from contextlib import ExitStack, contextmanager
import os

import roma
import torch
import torch.nn.functional as F

from flowhmr.hip_kernels.mhr_kernels import (
    launch_mhr_decode_head_pred_body,
    launch_mhr_joint_to_skel_and_pose_feats,
    launch_mhr_prepare_model_params,
    launch_mhr_sparse_lbs,
    mhr_hip_available,
)


# Constant index tables matching sam_3d_body.models.modules.mhr_utils
_HAND_DOFS_IN_ORDER = (3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1)
_BODY_3DOF_ROT_IDXS = (
    0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 34, 35, 36, 37, 38, 39, 44, 45, 46, 53, 54, 55,
    64, 65, 66, 85, 69, 73, 86, 70, 79, 87, 71, 82, 88, 72, 76, 91, 92, 93,
    112, 96, 100, 113, 97, 106, 114, 98, 109, 115, 99, 103, 130, 131, 132,
)
_BODY_1DOF_ROT_IDXS = (
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52,
    56, 57, 58, 59, 60, 61, 62, 63, 67, 68, 74, 75, 77, 78, 80, 81, 83, 84, 89,
    90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120,
    121, 122, 123,
)
_BODY_TRANS_IDXS = (124, 125, 126, 127, 128, 129)
_BODY_HAND_OR_JAW_ZERO_IDXS = set(range(62, 116)) | {130, 131, 132}

_HEAD_BUF_CACHE: dict[tuple[int, int], dict[str, torch.Tensor]] = {}


def _get_mhr_const_buffers(device: torch.device) -> dict[str, torch.Tensor]:
    key = (id(device), device.index if device.index is not None else -1)
    cached = _HEAD_BUF_CACHE.get(key)
    if cached is not None:
        return cached

    c_3dof_src, mp_3dof_dst = [], []
    c_1dof_src, mp_1dof_dst = [], []
    c_off, mp_off = 0, 0
    for k in _HAND_DOFS_IN_ORDER:
        if k == 3:
            c_3dof_src.extend(range(c_off, c_off + 6))
            mp_3dof_dst.extend(range(mp_off, mp_off + 3))
        else:
            c_1dof_src.extend(range(c_off, c_off + 2 * k))
            mp_1dof_dst.extend(range(mp_off, mp_off + k))
        c_off += 2 * k
        mp_off += k

    zero_mask = torch.zeros(133, dtype=torch.uint8)
    for idx in _BODY_HAND_OR_JAW_ZERO_IDXS:
        zero_mask[idx] = 1

    bufs = {
        "hand_cont_3dof_src": torch.tensor(c_3dof_src, dtype=torch.int32, device=device),
        "hand_mp_3dof_dst": torch.tensor(mp_3dof_dst, dtype=torch.int32, device=device),
        "hand_cont_1dof_src": torch.tensor(c_1dof_src, dtype=torch.int32, device=device),
        "hand_mp_1dof_dst": torch.tensor(mp_1dof_dst, dtype=torch.int32, device=device),
        "body_3dof_out_idxs": torch.tensor(_BODY_3DOF_ROT_IDXS, dtype=torch.int32, device=device),
        "body_1dof_out_idxs": torch.tensor(_BODY_1DOF_ROT_IDXS, dtype=torch.int32, device=device),
        "body_trans_out_idxs": torch.tensor(_BODY_TRANS_IDXS, dtype=torch.int32, device=device),
        "body_hand_jaw_zero_mask": zero_mask.to(device=device),
    }
    _HEAD_BUF_CACHE[key] = bufs
    return bufs


def _get_head_hip_meta(head) -> dict[str, torch.Tensor]:
    meta = getattr(head, "_hip_mhr_meta", None)
    dev = head.scale_mean.device
    if meta is not None and meta["hand_joint_idxs_left"].device == dev:
        return meta

    nonhand_mask = torch.zeros(204, dtype=torch.uint8, device=dev)
    if head.enable_hand_model:
        nonhand_mask[head.nonhand_param_idxs.long()] = 1
        delta_wrist = (head.right_wrist_coords - head.root_coords).float().contiguous()
        local_to_world_wrist = head.local_to_world_wrist.float().contiguous()
        root_coords = head.root_coords.float().contiguous()
    else:
        delta_wrist = None
        local_to_world_wrist = None
        root_coords = None

    meta = {
        "hand_joint_idxs_left": head.hand_joint_idxs_left.to(dtype=torch.int32, device=dev).contiguous(),
        "hand_joint_idxs_right": head.hand_joint_idxs_right.to(dtype=torch.int32, device=dev).contiguous(),
        "nonhand_zero_mask": nonhand_mask.contiguous(),
        "local_to_world_wrist": local_to_world_wrist,
        "delta_wrist": delta_wrist,
        "root_coords": root_coords,
        "hand_pose_mean": head.hand_pose_mean.float().contiguous(),
        "hand_pose_comps": head.hand_pose_comps.float().contiguous(),
        "scale_mean": head.scale_mean.float().contiguous(),
        "scale_comps": head.scale_comps.float().contiguous(),
    }
    head._hip_mhr_meta = meta
    return meta


def _prepare_mhr_model_params(
    head,
    global_trans,
    global_rot,
    body_pose_params,
    hand_pose_params,
    scale_params,
    shape_params,
    scale_offsets=None,
):
    if scale_params.ndim == 1:
        scale_params = scale_params[None]
    if shape_params.ndim == 1:
        shape_params = shape_params[None]

    if mhr_hip_available(global_trans.device) and global_trans.dtype == torch.float32:
        batch_size = global_trans.shape[0]
        consts = _get_mhr_const_buffers(global_trans.device)
        meta = _get_head_hip_meta(head)
        scales = torch.addmm(meta["scale_mean"], scale_params, meta["scale_comps"])
        if scale_offsets is not None:
            scales = scales + scale_offsets
        if hand_pose_params is not None:
            # Project both left (0..B-1) and right (B..2B-1) hands in one addmm.
            hp_lr = torch.cat(
                (hand_pose_params[:, :54], hand_pose_params[:, 54:108]), dim=0
            )
            hand_cont_lr = torch.addmm(
                meta["hand_pose_mean"], hp_lr, meta["hand_pose_comps"]
            )
        else:
            hand_cont_lr = None
        model_params = torch.empty((batch_size, 204), dtype=torch.float32, device=global_trans.device)
        launch_mhr_prepare_model_params(
            global_trans.contiguous(),
            global_rot.contiguous(),
            body_pose_params.contiguous(),
            hand_cont_lr,
            scales.contiguous(),
            consts["hand_cont_3dof_src"],
            consts["hand_mp_3dof_dst"],
            consts["hand_cont_1dof_src"],
            consts["hand_mp_1dof_dst"],
            meta["hand_joint_idxs_left"],
            meta["hand_joint_idxs_right"],
            meta["nonhand_zero_mask"],
            meta["local_to_world_wrist"],
            meta["delta_wrist"],
            meta["root_coords"],
            model_params,
            head.enable_hand_model,
        )
        return shape_params, model_params

    if head.enable_hand_model:
        global_rot_ori = global_rot.clone()
        global_trans_ori = global_trans.clone()
        global_rot = roma.rotmat_to_euler(
            "xyz",
            roma.euler_to_rotmat("xyz", global_rot_ori) @ head.local_to_world_wrist,
        )
        global_trans = (
            -(
                roma.euler_to_rotmat("xyz", global_rot)
                @ (head.right_wrist_coords - head.root_coords)
                + head.root_coords
            )
            + global_trans_ori
        )

    body_pose_params = body_pose_params[..., :130]
    scales = head.scale_mean[None, :] + scale_params @ head.scale_comps
    if scale_offsets is not None:
        scales = scales + scale_offsets

    full_pose_params = torch.cat(
        [global_trans * 10, global_rot, body_pose_params], dim=1
    )
    if hand_pose_params is not None:
        full_pose_params = head.replace_hands_in_pose(full_pose_params, hand_pose_params)
    model_params = torch.cat([full_pose_params, scales], dim=1)
    if head.enable_hand_model:
        model_params[:, head.nonhand_param_idxs] = 0
    return shape_params, model_params


def _compute_joint_depths(joint_parents: torch.Tensor) -> tuple[torch.Tensor, int]:
    parents = joint_parents.detach().cpu().tolist()
    depths = [0] * len(parents)
    for idx, parent in enumerate(parents):
        depths[idx] = 0 if parent < 0 else depths[parent] + 1
    return (
        torch.tensor(depths, dtype=torch.int32, device=joint_parents.device),
        max(depths) if depths else 0,
    )


class _HandSkeleton(torch.nn.Module):
    def __init__(self, character, vertex_count, hand_joint_idx):
        super().__init__()
        self.character = character
        self.vertex_count = vertex_count
        self.register_buffer("hand_joint_idx", hand_joint_idx.long().contiguous())

        skel = character.skeleton
        pt_204 = character.parameter_transform.parameter_transform[:, :204].contiguous()
        self.register_buffer("pt_204", pt_204)
        self.register_buffer("joint_trans_offsets", skel.joint_translation_offsets.contiguous())
        self.register_buffer("joint_prerotations", skel.joint_prerotations.contiguous())
        self.register_buffer("joint_parents_i32", skel.joint_parents.to(torch.int32).contiguous())
        depths, max_depth = _compute_joint_depths(skel.joint_parents)
        self.register_buffer("joint_depths_i32", depths.contiguous())
        self.max_depth = max_depth

    def forward(self, identity, params, _face):
        state = self.forward_state_only(identity, params)
        # MHRHead expects vertices, but its active hand keypoint rows give
        # every vertex zero weight. Keep its tensor layout and regression intact.
        return params.new_zeros((params.shape[0], self.vertex_count, 3)), state

    def forward_state_only(self, identity, params):
        if mhr_hip_available(params.device) and params.dtype == torch.float32 and params.shape[1] == 204:
            joint_params = F.linear(params, self.pt_204)
            skel_state = torch.empty((params.shape[0], 127, 8), dtype=torch.float32, device=params.device)
            launch_mhr_joint_to_skel_and_pose_feats(
                joint_params,
                self.joint_trans_offsets,
                self.joint_prerotations,
                self.joint_parents_i32,
                self.joint_depths_i32,
                None,
                skel_state,
                None,
                None,
                self.max_depth,
            )
            return skel_state
        full_params = torch.cat((params, torch.zeros_like(identity)), dim=1)
        joint_params = self.character.model_parameters_to_joint_parameters(full_params)
        return self.character.joint_parameters_to_skeleton_state(joint_params)

    def mhr_forward_sparse(
        self,
        head,
        global_trans,
        global_rot,
        body_pose_params,
        hand_pose_params,
        scale_params,
        shape_params,
        expr_params=None,
        return_keypoints=False,
        do_pcblend=True,
        return_joint_coords=False,
        return_model_params=False,
        return_joint_rotations=False,
        scale_offsets=None,
        vertex_offsets=None,
    ):
        shape_params, model_params = _prepare_mhr_model_params(
            head,
            global_trans,
            global_rot,
            body_pose_params,
            hand_pose_params,
            scale_params,
            shape_params,
            scale_offsets=scale_offsets,
        )
        curr_skel_state = self.forward_state_only(shape_params, model_params)
        curr_joint_coords = curr_skel_state[..., :3] * 0.01

        to_return = [None]
        if return_keypoints:
            batch_size = curr_joint_coords.shape[0]
            kpts = curr_joint_coords.new_zeros((batch_size, 70, 3))
            kpts[:, 21:42] = curr_joint_coords[:, self.hand_joint_idx]
            to_return.append(kpts)
        if return_joint_coords:
            to_return.append(curr_joint_coords)
        if return_model_params:
            to_return.append(model_params)
        if return_joint_rotations:
            to_return.append(roma.unitquat_to_rotmat(curr_skel_state[..., 3:7]))
        return to_return[0] if len(to_return) == 1 else tuple(to_return)


def _skel_state_to_mat(skel_state: torch.Tensor) -> torch.Tensor:
    t = skel_state[..., :3]
    q = skel_state[..., 3:7]
    s = skel_state[..., 7:8]
    rot = roma.unitquat_to_rotmat(q) * s.unsqueeze(-1)
    mat = skel_state.new_zeros(skel_state.shape[:-1] + (4, 4))
    mat[..., :3, :3] = rot
    mat[..., :3, 3] = t
    mat[..., 3, 3] = 1.0
    return mat


class _BodySparseMHR(torch.nn.Module):
    """Exact sparse-vertex MHR evaluation restricted to the 70 body keypoints."""

    def __init__(self, core, mapping):
        super().__init__()
        character = core.character_torch
        pc = core.pose_correctives_model
        face_m = core.face_expressions_model
        lbs = character.linear_blend_skinning
        bs = character.blend_shape

        self.character = character
        self.pose_correctives_model = pc
        self.vertex_count = int(character.mesh.rest_vertices.shape[0])

        active = (mapping[:70, : self.vertex_count] != 0).any(dim=0).nonzero(as_tuple=True)[0].to(dtype=torch.long)
        self.register_buffer("active", active)

        compact_map = torch.cat(
            (mapping[:70, active], mapping[:70, self.vertex_count :]),
            dim=1,
        ).contiguous()
        self.register_buffer("compact_kp_map", compact_map)

        bs_sv = bs.shape_vectors[:, active, :].contiguous()
        bs_base = bs.base_shape[active, :].contiguous()
        face_sv = face_m.shape_vectors[:, active, :].contiguous()
        self.register_buffer("bs_sv", bs_sv)
        self.register_buffer("bs_base", bs_base)
        self.register_buffer("face_sv", face_sv)
        self.register_buffer("bs_sv_flat", bs_sv.reshape(bs_sv.shape[0], -1).contiguous())
        self.register_buffer("bs_base_flat", bs_base.reshape(-1).contiguous())
        self.register_buffer("face_sv_flat", face_sv.reshape(face_sv.shape[0], -1).contiguous())

        pc0 = pc.pose_dirs_predictor._modules["0"]
        pc2 = pc.pose_dirs_predictor._modules["2"]
        s0, s1 = [int(v) for v in pc0.sparse_shape]
        pc0_w = torch.zeros((s0, s1), device=active.device, dtype=pc0.sparse_weight.dtype)
        pc0_w.index_put_((pc0.sparse_indices[0].long(), pc0.sparse_indices[1].long()), pc0.sparse_weight, accumulate=True)
        self.register_buffer("pc0_w", pc0_w.contiguous())
        pc0_b = getattr(pc0, "bias", None)
        self.register_buffer("pc0_b", pc0_b.contiguous() if pc0_b is not None else None)

        w2_sub = pc2.weight.view(self.vertex_count, 3, -1)[active].reshape(active.numel() * 3, -1).contiguous()
        self.register_buffer("pc2_w", w2_sub)
        pc2_b = getattr(pc2, "bias", None)
        b2_sub = pc2_b.view(self.vertex_count, 3)[active].reshape(-1).contiguous() if pc2_b is not None else None
        self.register_buffer("pc2_b", b2_sub)

        v_flat = lbs.vert_indices_flattened.long()
        mask = torch.isin(v_flat, active)
        inv_map = torch.full((self.vertex_count,), -1, device=active.device, dtype=torch.long)
        inv_map[active] = torch.arange(active.numel(), device=active.device, dtype=torch.long)
        k_sub = inv_map[v_flat[mask]].contiguous()
        j_sub = lbs.skin_indices_flattened[mask].long().contiguous()
        w_sub_flat = lbs.skin_weights_flattened[mask].contiguous()
        self.register_buffer("k_sub", k_sub)
        self.register_buffer("j_sub", j_sub)
        self.register_buffer("w_sub", w_sub_flat.view(1, -1, 1).contiguous())

        # CSR representation sorted by active vertex index for atomic-free HIP LBS.
        order = torch.argsort(k_sub, stable=True)
        k_sorted = k_sub[order]
        counts = torch.bincount(k_sorted, minlength=active.numel())
        csr_ptr = torch.zeros(active.numel() + 1, dtype=torch.int32, device=active.device)
        csr_ptr[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
        self.register_buffer("lbs_csr_ptr", csr_ptr.contiguous())
        self.register_buffer("lbs_j_csr", j_sub[order].to(torch.int32).contiguous())
        self.register_buffer("lbs_w_csr", w_sub_flat[order].float().contiguous())

        inv_bind = _skel_state_to_mat(lbs.inverse_bind_pose)
        self.register_buffer("inv_bind_mat", inv_bind.unsqueeze(0).contiguous())
        self.register_buffer("inv_bind_mat_3x4", inv_bind[:, :3, :].float().contiguous())

        skel = character.skeleton
        pt_204 = character.parameter_transform.parameter_transform[:, :204].contiguous()
        self.register_buffer("pt_204", pt_204)
        self.register_buffer("joint_trans_offsets", skel.joint_translation_offsets.contiguous())
        self.register_buffer("joint_prerotations", skel.joint_prerotations.contiguous())
        self.register_buffer("joint_parents_i32", skel.joint_parents.to(torch.int32).contiguous())
        depths, max_depth = _compute_joint_depths(skel.joint_parents)
        self.register_buffer("joint_depths_i32", depths.contiguous())
        self.max_depth = max_depth

    def forward_compact(
        self,
        identity,
        params,
        face_expr,
        apply_correctives: bool = True,
        out_scale: float = 1.0,
    ):
        if mhr_hip_available(params.device) and params.dtype == torch.float32 and params.shape[1] == 204:
            batch_size = identity.shape[0]
            n_verts = self.active.numel()
            joint_params = F.linear(params, self.pt_204)
            skel_state = torch.empty((batch_size, 127, 8), dtype=torch.float32, device=params.device)
            pose_feats = (
                torch.empty((batch_size, 125 * 6), dtype=torch.float32, device=params.device)
                if apply_correctives else None
            )
            t_skin = torch.empty((batch_size, 127, 3, 4), dtype=torch.float32, device=params.device)
            launch_mhr_joint_to_skel_and_pose_feats(
                joint_params,
                self.joint_trans_offsets,
                self.joint_prerotations,
                self.joint_parents_i32,
                self.joint_depths_i32,
                self.inv_bind_mat_3x4,
                skel_state,
                pose_feats,
                t_skin,
                self.max_depth,
            )

            unposed_flat = torch.addmm(self.bs_base_flat, identity, self.bs_sv_flat)
            if face_expr is not None:
                unposed_flat = unposed_flat + face_expr @ self.face_sv_flat
            if apply_correctives:
                h = F.relu(F.linear(pose_feats, self.pc0_w, self.pc0_b))
                unposed_flat = unposed_flat + F.linear(h, self.pc2_w, self.pc2_b)

            out_k = torch.empty((batch_size, n_verts, 3), dtype=torch.float32, device=params.device)
            launch_mhr_sparse_lbs(
                unposed_flat.view(batch_size, n_verts, 3),
                t_skin,
                self.lbs_csr_ptr,
                self.lbs_j_csr,
                self.lbs_w_csr,
                out_k,
                out_scale=out_scale,
            )
            return out_k, skel_state

        full_params = torch.cat((params, torch.zeros_like(identity)), dim=1)
        joint_params = self.character.model_parameters_to_joint_parameters(full_params)
        skel_state = self.character.joint_parameters_to_skeleton_state(joint_params)

        unposed = torch.einsum("nkd,bn->bkd", self.bs_sv, identity) + self.bs_base
        if face_expr is not None:
            unposed = unposed + torch.einsum("nkd,bn->bkd", self.face_sv, face_expr)
        if apply_correctives:
            pc_feats = self.pose_correctives_model._pose_features_from_joint_params(joint_params)
            h = F.relu(F.linear(pc_feats, self.pc0_w, self.pc0_b))
            pc_out = F.linear(h, self.pc2_w, self.pc2_b).view(identity.shape[0], self.active.numel(), 3)
            unposed = unposed + pc_out

        t_skel = _skel_state_to_mat(skel_state)
        t_skin = torch.matmul(t_skel, self.inv_bind_mat)
        pts = unposed[:, self.k_sub, :]
        tj = t_skin[:, self.j_sub, :3, :]
        p_t = torch.einsum("bmij,bmj->bmi", tj[..., :3], pts) + tj[..., 3]
        out_k = torch.zeros_like(unposed)
        out_k.index_add_(1, self.k_sub, p_t * self.w_sub)
        if out_scale != 1.0:
            out_k = out_k * out_scale
        return out_k, skel_state

    def forward(self, identity, params, face_expr, apply_correctives: bool = True):
        out_k, skel_state = self.forward_compact(identity, params, face_expr, apply_correctives=apply_correctives)
        verts_out = params.new_zeros((identity.shape[0], self.vertex_count, 3))
        verts_out.index_copy_(1, self.active, out_k)
        return verts_out, skel_state

    def mhr_forward_sparse(
        self,
        head,
        global_trans,
        global_rot,
        body_pose_params,
        hand_pose_params,
        scale_params,
        shape_params,
        expr_params=None,
        return_keypoints=False,
        do_pcblend=True,
        return_joint_coords=False,
        return_model_params=False,
        return_joint_rotations=False,
        scale_offsets=None,
        vertex_offsets=None,
    ):
        shape_params, model_params = _prepare_mhr_model_params(
            head,
            global_trans,
            global_rot,
            body_pose_params,
            hand_pose_params,
            scale_params,
            shape_params,
            scale_offsets=scale_offsets,
        )
        curr_verts_k, curr_skel_state = self.forward_compact(
            shape_params, model_params, expr_params, out_scale=0.01
        )
        curr_joint_coords = curr_skel_state[..., :3] * 0.01

        to_return = [None]
        if return_keypoints:
            compact = torch.cat([curr_verts_k, curr_joint_coords], dim=1)
            kpts = (
                (self.compact_kp_map @ compact.permute(1, 0, 2).flatten(1, 2))
                .reshape(70, compact.shape[0], 3)
                .permute(1, 0, 2)
            )
            to_return.append(kpts)
        if return_joint_coords:
            to_return.append(curr_joint_coords)
        if return_model_params:
            to_return.append(model_params)
        if return_joint_rotations:
            to_return.append(roma.unitquat_to_rotmat(curr_skel_state[..., 3:7]))
        return to_return[0] if len(to_return) == 1 else tuple(to_return)


def make_hand_skeleton(head):
    """Use skeleton-only MHR only with the verified TorchScript hand mapping."""
    core = getattr(head, "mhr", None)
    if not getattr(head, "enable_hand_model", False) or not isinstance(core, torch.jit.ScriptModule):
        return None
    character = getattr(core, "character_torch", None)
    if not (callable(getattr(character, "model_parameters_to_joint_parameters", None)) and
            callable(getattr(character, "joint_parameters_to_skeleton_state", None))):
        return None
    vertices = getattr(getattr(character, "mesh", None), "rest_vertices", None)
    mapping = getattr(head, "keypoint_mapping", None)
    if vertices is None or mapping is None or vertices.shape != (18439, 3) or mapping.shape != (308, 18439 + 127):
        return None
    count = vertices.shape[0]
    active = mapping[21:42].detach().cpu()
    if (torch.count_nonzero(active[:, :count]) or torch.count_nonzero(active[:, count:]) != 21 or
            not torch.all((active[:, count:] == 1).sum(dim=1) == 1)):
        return None
    nz = (active[:, count:] == 1).nonzero(as_tuple=False)
    hand_joint_idx = nz[:, 1].to(device=mapping.device)
    return _HandSkeleton(character, count, hand_joint_idx)


def make_body_sparse(head):
    """Use sparse-vertex MHR when body pose regression only reads the 70 body keypoints."""
    if os.environ.get("FLOWHMR_BODY_SPARSE_MHR", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    core = getattr(head, "mhr", None)
    if getattr(head, "enable_hand_model", False) or not isinstance(core, torch.jit.ScriptModule):
        return None
    character = getattr(core, "character_torch", None)
    pc = getattr(core, "pose_correctives_model", None)
    face_m = getattr(core, "face_expressions_model", None)
    if character is None or pc is None or face_m is None:
        return None
    vertices = getattr(getattr(character, "mesh", None), "rest_vertices", None)
    mapping = getattr(head, "keypoint_mapping", None)
    if vertices is None or mapping is None or vertices.shape != (18439, 3) or mapping.shape != (308, 18439 + 127):
        return None
    predictor = getattr(pc, "pose_dirs_predictor", None)
    mods = getattr(predictor, "_modules", None)
    if not mods or "0" not in mods or "2" not in mods:
        return None
    try:
        return _BodySparseMHR(core, mapping)
    except Exception:
        return None


def _cast_fp32(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() and obj.dtype != torch.float32 else obj
    if isinstance(obj, tuple):
        return tuple(_cast_fp32(x) for x in obj)
    if isinstance(obj, list):
        return [_cast_fp32(x) for x in obj]
    return obj


def _bf16_decoder_layers(stack, decoder):
    if os.environ.get("FLOWHMR_SAM_DECODER_BF16", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    layers = getattr(decoder, "layers", None)
    if not layers:
        return
    try:
        param = next(decoder.parameters())
    except StopIteration:
        return
    if param.device.type != "cuda":
        return
    from flowhmr.runtime_rocm import supports_bf16

    if not supports_bf16(torch, param.device):
        return
    for layer in layers:
        orig_forward = layer.forward

        def wrapped_forward(*args, _orig=orig_forward, **kwargs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = _orig(*args, **kwargs)
            return _cast_fp32(out)

        stack.callback(setattr, layer, "forward", orig_forward)
        layer.forward = wrapped_forward


def _fast_head_forward(head, sparse_mhr, orig_forward, x, init_estimate=None, do_pcblend=True, slim_keypoints=False):
    if (
        slim_keypoints
        or not do_pcblend
        or getattr(head, "body_cont_dim", None) != 260
        or not mhr_hip_available(x.device)
        or x.dtype != torch.float32
    ):
        return orig_forward(x, init_estimate=init_estimate, do_pcblend=do_pcblend, slim_keypoints=slim_keypoints)

    batch_size = x.shape[0]
    pred = head.proj(x)
    if init_estimate is not None:
        pred = pred + init_estimate
    pred = pred.contiguous()

    consts = _get_mhr_const_buffers(x.device)
    global_rot_euler = torch.empty((batch_size, 3), dtype=torch.float32, device=x.device)
    pred_pose_euler = torch.empty((batch_size, 133), dtype=torch.float32, device=x.device)
    launch_mhr_decode_head_pred_body(
        pred,
        consts["body_3dof_out_idxs"],
        consts["body_1dof_out_idxs"],
        consts["body_trans_out_idxs"],
        consts["body_hand_jaw_zero_mask"],
        global_rot_euler,
        pred_pose_euler,
    )
    global_trans = torch.zeros((batch_size, 3), dtype=torch.float32, device=x.device)

    count = 6 + head.body_cont_dim
    pred_pose_cont = pred[:, 6:count]
    pred_shape = pred[:, count : count + head.num_shape_comps]
    count += head.num_shape_comps
    pred_scale = pred[:, count : count + head.num_scale_comps]
    count += head.num_scale_comps
    pred_hand = pred[:, count : count + head.num_hand_comps * 2]
    count += head.num_hand_comps * 2
    pred_face = torch.zeros((batch_size, head.num_face_comps), dtype=torch.float32, device=x.device)

    _, j3d, jcoords, mhr_model_params = sparse_mhr.mhr_forward_sparse(
        head,
        global_trans=global_trans,
        global_rot=global_rot_euler,
        body_pose_params=pred_pose_euler,
        hand_pose_params=pred_hand,
        scale_params=pred_scale,
        shape_params=pred_shape,
        expr_params=pred_face,
        do_pcblend=do_pcblend,
        return_keypoints=True,
        return_joint_coords=True,
        return_model_params=True,
        return_joint_rotations=False,
    )
    j3d_neg = j3d.clone()
    j3d_neg[..., 1:3] = -j3d_neg[..., 1:3]
    jcoords_neg = jcoords.clone()
    jcoords_neg[..., 1:3] = -jcoords_neg[..., 1:3]

    if head._faces_np is None:
        head._faces_np = head.faces.detach().cpu().numpy()

    return {
        "pred_pose_raw": pred[:, : 6 + head.body_cont_dim],
        "pred_pose_rotmat": None,
        "global_rot": global_rot_euler,
        "body_pose": pred_pose_euler,
        "shape": pred_shape,
        "scale": pred_scale,
        "hand": pred_hand,
        "face": pred_face,
        "pred_keypoints_3d": j3d_neg.reshape(batch_size, -1, 3),
        "pred_vertices": None,
        "pred_joint_coords": jcoords_neg.reshape(batch_size, -1, 3),
        "faces": head._faces_np,
        "joint_global_rots": None,
        "mhr_model_params": mhr_model_params,
    }


@contextmanager
def unmasked_features(model, hand_skeleton=None, *, keep_body_pose=False, body_sparse=None):
    """Keep decoder feedback and tokens; omit outputs not read by FlowHMR."""
    def no_mask(_batch, embeddings):
        _, unmasked = model.prompt_encoder.get_mask_embeddings(None, embeddings.shape[0], embeddings.shape[2:])
        return unmasked.to(embeddings)

    def omit_last_pose(decoder, args, kwargs):
        predict = kwargs.get("token_to_pose_output_fn")
        if predict is None:
            return None
        last = len(decoder.layers) - 1

        def predict_if_used(tokens, prev_pose_output, layer_idx):
            if layer_idx == last:
                return {}  # Body hand boxes are computed separately from the final tokens.
            return predict(tokens, prev_pose_output=prev_pose_output, layer_idx=layer_idx)

        return args, {**kwargs, "token_to_pose_output_fn": predict_if_used}

    def omit_surface_projection(_head, _args, outputs):
        # The decoder feeds back only skeletal keypoints. Keep sparse active
        # vertices inside MHR where the body keypoint regressor still depends on them.
        outputs["pred_vertices"] = None

    with ExitStack() as stack:
        # Restore instance state even if the hand-token hook or an OOM aborts a forward.
        if "_get_mask_prompt" in vars(model):
            stack.callback(setattr, model, "_get_mask_prompt", model._get_mask_prompt)
        else:
            stack.callback(delattr, model, "_get_mask_prompt")
        model._get_mask_prompt = no_mask
        for decoder in (model.decoder, model.decoder_hand):
            _bf16_decoder_layers(stack, decoder)
            if keep_body_pose and decoder is model.decoder:
                continue
            stack.callback(decoder.register_forward_pre_hook(omit_last_pose, with_kwargs=True).remove)
        for head in (model.head_pose, model.head_pose_hand):
            stack.callback(head.register_forward_hook(omit_surface_projection).remove)
        if hand_skeleton is not None:
            hand = model.head_pose_hand
            stack.callback(setattr, hand, "mhr", hand.mhr)
            hand.mhr = hand_skeleton
            orig_hand_fwd = hand.mhr_forward
            stack.callback(setattr, hand, "mhr_forward", orig_hand_fwd)
            hand.mhr_forward = lambda *a, _h=hand, _hs=hand_skeleton, **kw: _hs.mhr_forward_sparse(_h, *a, **kw)
            orig_hand_head_fwd = hand.forward
            stack.callback(setattr, hand, "forward", orig_hand_head_fwd)
            hand.forward = lambda *a, _h=hand, _hs=hand_skeleton, _orig=orig_hand_head_fwd, **kw: _fast_head_forward(_h, _hs, _orig, *a, **kw)
        if body_sparse is not None:
            body = model.head_pose
            stack.callback(setattr, body, "mhr", body.mhr)
            body.mhr = body_sparse
            orig_body_fwd = body.mhr_forward
            stack.callback(setattr, body, "mhr_forward", orig_body_fwd)
            body.mhr_forward = lambda *a, _b=body, _bs=body_sparse, **kw: _bs.mhr_forward_sparse(_b, *a, **kw)
            orig_body_head_fwd = body.forward
            stack.callback(setattr, body, "forward", orig_body_head_fwd)
            body.forward = lambda *a, _b=body, _bs=body_sparse, _orig=orig_body_head_fwd, **kw: _fast_head_forward(_b, _bs, _orig, *a, **kw)
        yield
