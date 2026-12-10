from contextlib import nullcontext
import datetime
import os
import os.path as osp
import queue
import sys
import threading
import time
import weakref
from typing import Callable, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch import Tensor

from flowhmr.model_files import missing_model_paths, sam3d_paths
from flowhmr.runtime_rocm import supports_bf16, uses_shared_memory

from .runtime_capabilities import SAMMemoryError
from .sam_batch import MIB, SAMBatchPlanner, memory_error_resource
from .sam_feature_only import make_body_sparse, make_hand_skeleton

# Repo root + local sam_3d_body package path
_repo_root = osp.normpath(osp.join(osp.dirname(__file__), "..", ".."))
_sam_repo_dir = osp.join(_repo_root, "third_party", "sam-3d-body")
if _sam_repo_dir not in sys.path:
    sys.path.insert(0, _sam_repo_dir)

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body


# Visualize function (module-level cache)
_visualize_fn_cache = None


def get_visualize_fn():
    global _visualize_fn_cache
    if _visualize_fn_cache is not None:
        return _visualize_fn_cache

    from sam_3d_body.metadata.mhr70 import pose_info as mhr70_pose_info
    from flowhmr.utils.runtime_sam_vis import build_visualize_fn

    _visualize_fn_cache = build_visualize_fn(mhr70_pose_info)
    return _visualize_fn_cache


# Sparse hand conditioning: decode the two hand decoders on one seeded frame per
# ``hand_stride``-wide interval, then linearly interpolate the hand token slots.
HAND_SAMPLE_SEED = 20261014
SAM_HAND_STRIDES = (1, 2, 4)


def sample_hand_frames(total: int, stride: int, seed: int) -> np.ndarray:
    """One seeded random frame per ``stride``-wide interval.

    Rows before the first sample and after the last are held constant by
    :func:`fill_hand_slots`, so the endpoints never extrapolate.
    """
    if total < 1 or stride < 1:
        raise ValueError("Frame count and hand stride must be positive")
    rng = np.random.RandomState(seed)
    return np.array(
        [int(rng.randint(start, min(start + stride, total))) for start in range(0, total, stride)],
        dtype=np.int64,
    )


def fill_hand_slots(tokens: Tensor, indices: np.ndarray, *, in_place=False) -> Tensor:
    """Blend the 2048 hand slots linearly between sampled frames, ends held.

    Rows outside ``indices`` must carry NaN in the hand slots, which is what
    ``lite_sam_infer.extract_tokens`` leaves behind when only the sampled frames
    were decoded.
    """
    total = tokens.shape[0]
    idx = torch.as_tensor(np.asarray(indices, dtype=np.int64))
    if idx.numel() == 0 or int(idx.min()) < 0 or int(idx.max()) >= total:
        raise ValueError("Hand sample indices must stay inside the token array")
    hand = tokens[:, 1024:]
    filled = tokens if in_place else tokens.clone()
    if not hand.shape[1]:
        return filled
    unsampled = torch.ones(total, dtype=torch.bool)
    unsampled[idx] = False
    block = max(1, 8 * MIB // (5 * hand.shape[1] * hand.element_size()))
    for start in range(0, total, block):
        stop = min(start + block, total)
        if not bool(torch.isnan(hand[start:stop][unsampled[start:stop]]).all()):
            raise RuntimeError("Expected unset hand slots to hold NaN before filling")
        if idx.numel() == 1:
            filled[start:stop, 1024:] = hand[idx[0]].clone()
            continue
        position = torch.arange(start, stop)
        right = torch.searchsorted(idx, position, right=True).clamp(1, idx.numel() - 1)
        left = (right - 1).clamp_min(0)
        span = (idx[right] - idx[left]).clamp_min(1).float()
        weight = ((position - idx[left]).float() / span).clamp(0.0, 1.0).unsqueeze(-1)
        filled[start:stop, 1024:] = hand[idx[left]] * (1.0 - weight) + hand[idx[right]] * weight
    return filled


class Sam3DTokenExtractor:
    """Drop-in wrapper that adds ``extract_frame`` to an unmodified SAM3DBodyEstimator.

    Installs forward hooks on decoder / decoder_hand to capture pose tokens
    without modifying the sam-3d-body source code.
    """

    def __init__(self, estimator, *, frame_batch_size=16,
                 use_gpu_preprocess=True, hand_stride=1, hand_seed=HAND_SAMPLE_SEED,
                 fast_features=False, cpu_backbone=False, xpu_backbone=None):
        self.estimator = estimator
        self.faces = estimator.faces
        if type(frame_batch_size) is not int or frame_batch_size < 1:
            raise ValueError("frame_batch_size must be a positive integer")
        if type(hand_stride) is not int or hand_stride not in SAM_HAND_STRIDES:
            raise ValueError("hand_stride must be one of {1, 2, 4}")
        if type(hand_seed) is not int:
            raise ValueError("hand_seed must be an integer")
        self.frame_batch_size = frame_batch_size
        self.use_gpu_preprocess = bool(use_gpu_preprocess)
        self.hand_stride = hand_stride
        self.hand_seed = hand_seed
        self.fast_features = fast_features
        self.cpu_backbone = cpu_backbone
        self._xpu_backbone = xpu_backbone
        self._hand_skeleton = make_hand_skeleton(estimator.model.head_pose_hand) if fast_features else None
        self._body_sparse = make_body_sparse(estimator.model.head_pose) if fast_features else None
        self._capture_tokens = False
        self._body_tokens: List[torch.Tensor] = []
        self._hand_tokens: List[torch.Tensor] = []
        self._hooks = self._install_hooks()

    @property
    def xpu_backbone_device(self):
        return self._xpu_backbone.device if self._xpu_backbone is not None else None

    def release_accelerator(self):
        if self._xpu_backbone is not None:
            self._xpu_backbone.release_accelerator()

    def _install_hooks(self) -> List[torch.utils.hooks.RemovableHandle]:
        model = self.estimator.model
        extractor_ref = weakref.ref(self)

        def _body_hook(_module, _input, output):
            # output = (pose_token, pose_output); pose_token: (B*P, num_tok, D)
            extractor = extractor_ref()
            if extractor is not None and extractor._capture_tokens:
                extractor._body_tokens.append(output[0].detach())

        def _hand_hook(_module, _input, output):
            extractor = extractor_ref()
            if extractor is not None and extractor._capture_tokens:
                extractor._hand_tokens.append(output[0].detach())

        h1 = model.decoder.register_forward_hook(_body_hook)
        h2 = model.decoder_hand.register_forward_hook(_hand_hook)
        return [h1, h2]

    # Core: single-frame extraction
    @torch.no_grad()
    def extract_frame(
        self,
        img: Union[str, np.ndarray],
        bboxes=None,
        masks=None,
        cam_int=None,
        det_cat_id: int = 0,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        inference_type: str = "full",
        is_vis: bool = False,
    ) -> Tuple[Tensor, list]:
        self._body_tokens.clear()
        self._hand_tokens.clear()

        self._capture_tokens = True
        try:
            all_out = self.estimator.process_one_image(
                img,
                bboxes=bboxes,
                masks=masks,
                cam_int=cam_int,
                det_cat_id=det_cat_id,
                bbox_thr=bbox_thr,
                nms_thr=nms_thr,
                use_mask=use_mask,
                inference_type=inference_type,
            )
        finally:
            self._capture_tokens = False

        if not all_out:
            return torch.zeros(0), all_out

        if inference_type != "full":
            return torch.zeros(0), all_out

        if len(self._body_tokens) < 1 or len(self._hand_tokens) < 2:
            raise RuntimeError(
                f"SAM token capture failed: "
                f"body_tokens={len(self._body_tokens)}, hand_tokens={len(self._hand_tokens)}"
            )
        # body_tokens: [body_first_pass, keypoint_prompt_pass]
        # hand_tokens: [lhand_pass, rhand_pass]
        body_token = self._body_tokens[0]
        lhand_token = self._hand_tokens[0]
        rhand_token = self._hand_tokens[1]

        all_token = torch.cat(
            [
                body_token[0, 0, :],
                lhand_token[0, 0, :],
                rhand_token[0, 0, :],
            ]
        ).cpu()

        return all_token, all_out

    def extract_frames(self, images, boxes, cameras, *, frame_batch_size=None,
                       use_gpu_preprocess=None, hand_boxes_out=None, hand_boxes_only=False,
                       merge_hands=True, hand_indices=None, masks=None, observations_out=None) -> Tensor:
        """Extract body and both hand tokens without full SAM postprocessing.

        Defaults use sixteen video frames per batch and GPU crop preprocessing.
        Each chunk runs its body batch followed by both hands in one batch.
        ``hand_indices`` (positions inside ``images``) limits the two hand
        decoders to those frames; the other rows get NaN hand slots that
        :func:`fill_hand_slots` interpolates afterwards.
        ``masks`` (frames, H, W) optionally conditions the body crop on the
        selected person; smaller masks are upsampled to the frame size.
        ``extract_frame`` continues to return complete SAM visualization data.
        """
        from .lite_sam_infer import extract_tokens

        batch_size = self.frame_batch_size if frame_batch_size is None else frame_batch_size
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("frame_batch_size must be a positive integer")
        if len(images) != len(boxes) or len(images) != len(cameras):
            raise ValueError("Expected one box and one camera per image")
        if not images:
            return torch.empty((0, 2, 4) if hand_boxes_only else (0, 3072), dtype=torch.float32)
        gpu_preprocess = self.use_gpu_preprocess if use_gpu_preprocess is None else bool(use_gpu_preprocess)
        if self._xpu_backbone is not None:
            gpu_preprocess = False
        if masks is not None:
            masks = np.asarray(masks)
            if masks.ndim == 4 and masks.shape[-1] == 1:
                masks = masks[..., 0]
            if masks.ndim != 3 or masks.shape[0] != len(images):
                raise ValueError("masks must have shape (frames, H, W) matching the images")
        if hand_indices is not None:
            hand_indices = np.asarray(hand_indices, dtype=np.int64)
            if hand_indices.size and (hand_indices.min() < 0 or hand_indices.max() >= len(images)):
                raise ValueError("hand_indices must stay inside the images")
        self._body_tokens.clear()
        self._hand_tokens.clear()
        tokens = []
        target_h, target_w = images[0].shape[:2]
        for start in range(0, len(images), batch_size):
            stop = start + batch_size
            local = None
            if hand_indices is not None and not hand_boxes_only:
                local = hand_indices[(hand_indices >= start) & (hand_indices < stop)] - start
            batch_masks = None
            if masks is not None:
                batch_masks = masks[start:stop]
                if batch_masks.shape[1:] != (target_h, target_w):
                    import cv2

                    batch_masks = np.stack([
                        cv2.resize(frame_mask.astype(np.uint8), (target_w, target_h),
                                   interpolation=cv2.INTER_NEAREST)
                        for frame_mask in batch_masks
                    ])
            tokens.append(extract_tokens(
                self.estimator, images[start:stop], boxes[start:stop], cameras[start:stop],
                gpu_preprocess=gpu_preprocess, merge_hands=merge_hands,
                hand_boxes_out=hand_boxes_out, hand_boxes_only=hand_boxes_only,
                hand_indices=local, fast_features=self.fast_features, hand_skeleton=self._hand_skeleton,
                body_sparse=self._body_sparse,
                masks=batch_masks,
                observations_out=observations_out,
            ))
        return tokens[0] if len(tokens) == 1 else torch.cat(tokens)

    def close(self):
        """Remove this wrapper's hooks without changing the underlying model."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._body_tokens.clear()
        self._hand_tokens.clear()
        self.release_accelerator()

    # Helpers
    @staticmethod
    def _get_total_frames(video_path: str) -> int:
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise ValueError(f"cannot open video: {video_path}")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                total = 0
                while cap.grab():
                    total += 1
            return total
        finally:
            cap.release()

    @staticmethod
    def _pad_crop(tensor: Tensor, target_len: int) -> Tensor:
        if target_len < 0:
            raise ValueError(f"target_len must be >= 0, got {target_len}")
        if tensor.ndim == 0:
            raise ValueError("tensor must have at least 1 dimension")

        src_len = int(tensor.shape[0])
        if target_len == 0:
            return tensor[:0]

        if src_len == 0:
            out_shape = (target_len, *tensor.shape[1:])
            return torch.zeros(out_shape, dtype=tensor.dtype, device=tensor.device)

        if src_len < target_len:
            pad_shape = [target_len - src_len] + [1] * (tensor.ndim - 1)
            pad = tensor[-1:].repeat(*pad_shape)
            tensor = torch.cat([tensor, pad], dim=0)

        return tensor[:target_len]

    # Video-level: extract tokens for all frames
    def extract_video_tokens(
        self,
        video_path: str,
        *,
        bbox_xyxy: Tensor,
        K_all: Tensor,
        token_dim: int = 3072,
        inference_type: str = "full",
        use_mask: bool = False,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        max_frames: Optional[int] = None,
        start_frame: int = 0,
        progress_cb: Optional[Callable[[str, int, Optional[int], str], None]] = None,
        frame_batch_size: Optional[int] = None,
        use_gpu_preprocess: Optional[bool] = None,
        sam_hand_stride: Optional[int] = None,
        adaptive_batch: bool = False,
        batch_cb: Optional[Callable[[dict], None]] = None,
        hand_boxes_out: Optional[list] = None,
        observations_out: Optional[list] = None,
        _hand_boxes_only: bool = False,
        masks: Optional[np.ndarray] = None,
    ) -> Tensor:
        if inference_type != "full":
            raise ValueError("extract_video_tokens only supports inference_type='full'")
        if use_mask and (_hand_boxes_only or hand_boxes_out is not None):
            raise ValueError("Hand boxes require the batched SAM path")
        if observations_out is not None and (use_mask or _hand_boxes_only):
            raise ValueError("Body observations require the batched SAM token path")
        batch_size = self.frame_batch_size if frame_batch_size is None else frame_batch_size
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("frame_batch_size must be a positive integer")
        hand_stride = self.hand_stride if sam_hand_stride is None else sam_hand_stride
        if type(hand_stride) is not int or hand_stride not in SAM_HAND_STRIDES:
            raise ValueError("sam_hand_stride must be 1, 2 or 4")
        if hand_stride > 1 and use_mask:
            raise ValueError("sam_hand_stride > 1 is not supported together with use_mask")
        if masks is not None:
            if use_mask:
                raise ValueError("masks and use_mask are mutually exclusive")
            from .sam2_person_inputs import PackedMasks

            masks = masks if isinstance(masks, PackedMasks) else np.asarray(masks)
            if masks.ndim == 4 and masks.shape[-1] == 1:
                masks = masks[..., 0]
            if masks.ndim != 3:
                raise ValueError("masks must have shape (frames, H, W)")

        device = torch.device(self.estimator.device)
        total_frames = self._get_total_frames(video_path)

        bbox_xyxy = bbox_xyxy.detach().cpu().to(torch.float32)
        K_all = K_all.detach().cpu().to(torch.float32)
        bbox_xyxy = self._pad_crop(bbox_xyxy, total_frames)
        K_all = self._pad_crop(K_all, total_frames)

        end = min(total_frames, max_frames) if max_frames is not None and max_frames > 0 else total_frames
        if not 0 <= start_frame < end:
            raise ValueError(f"Invalid SAM frame range: [{start_frame},{end})")
        pbar_total = end - start_frame
        output = None
        planner = None
        done = 0
        t_start = time.time()
        from .runtime_video_processing import open_video_at_frame

        cap = open_video_at_frame(video_path, start_frame, lambda: _call_progress(
            progress_cb, "sam", 0, pbar_total, "sam: start"))
        try:
            sampled_frames = (None if hand_stride == 1 or _hand_boxes_only else
                              sample_hand_frames(pbar_total, hand_stride, self.hand_seed) + start_frame)
            if adaptive_batch:
                width = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                height = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                if self.xpu_backbone_device is not None:
                    planner = SAMBatchPlanner(self.xpu_backbone_device, width * height * 3, host_processing=True)
                else:
                    planner = SAMBatchPlanner(device, width * height * 3)

            def hand_samples(first, count):
                if sampled_frames is None:
                    return None
                left, right = sampled_frames.searchsorted([first, first + count])
                return sampled_frames[left:right] - first

            _call_progress(progress_cb, "sam", 0, pbar_total, "sam: start")
            frames = []
            eof = False
            last_logged = 0
            steady_batch = 0
            is_hip = getattr(torch.version, "hip", None) is not None
            can_split_hands = not (use_mask or _hand_boxes_only)
            row_bytes = 4 * (8 if _hand_boxes_only else 3072) + (32 if hand_boxes_out is not None else 0)
            if observations_out is not None:
                row_bytes += 4 * (70*3 + 9)

            decode_q: queue.Queue = queue.Queue(maxsize=2)
            stop_decode = threading.Event()
            decode_chunk = 8

            def _decode_worker():
                chunk = []
                decoded = 0
                try:
                    while not stop_decode.is_set() and decoded < pbar_total:
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break
                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        del frame_bgr
                        chunk.append(rgb)
                        decoded += 1
                        if len(chunk) >= decode_chunk:
                            while not stop_decode.is_set():
                                try:
                                    decode_q.put(("frames", chunk), timeout=0.1)
                                    chunk = []
                                    break
                                except queue.Full:
                                    continue
                    if chunk and not stop_decode.is_set():
                        while not stop_decode.is_set():
                            try:
                                decode_q.put(("frames", chunk), timeout=0.1)
                                break
                            except queue.Full:
                                continue
                    if not stop_decode.is_set():
                        decode_q.put(("done", None), timeout=0.5)
                except Exception as exc:
                    with nullcontext():
                        try:
                            decode_q.put(("err", exc), timeout=0.5)
                        except queue.Full:
                            pass

            decode_thread = threading.Thread(target=_decode_worker, daemon=True)
            decode_thread.start()
            try:
                while done < pbar_total:
                    first = start_frame + done
                    remaining = len(frames) if eof else pbar_total - done
                    if not remaining:
                        break

                    def hand_crops(count):
                        samples = hand_samples(first, count)
                        hands = 0 if _hand_boxes_only else count if samples is None else len(samples)
                        return hands if planner.low_memory else 2 * hands

                    count = min(batch_size, remaining)
                    if planner is not None:
                        before = planner.before_batch()
                        pending_output = (pbar_total - done) * row_bytes
                        if sampled_frames is not None:
                            pending_output += 8 * MIB  # Bounded interpolation workspace.
                        try:
                            count = planner.choose(before, remaining, pending_output, hand_crops)
                        except SAMMemoryError as error:
                            can_save_memory = error.resource == "vram" or planner.shared_gpu
                            if not can_save_memory or planner.low_memory or not can_split_hands:
                                raise
                            planner.split_hands()
                            count = planner.choose(before, remaining, pending_output, hand_crops)
                        planner.begin()
                        if batch_cb is not None and planner.info["actual"] is None:
                            planner.record(count, before, succeeded=False)
                            batch_cb(planner.info.copy())
                    try:
                        while len(frames) < count and not eof:
                            kind, payload = decode_q.get()
                            if kind == "frames":
                                frames.extend(payload)
                            elif kind == "done":
                                eof = True
                            elif kind == "err":
                                raise payload
                    except (MemoryError, OSError, cv2.error) as error:
                        if planner is not None and memory_error_resource(error) == "ram":
                            raise SAMMemoryError("ram") from error
                        raise
                    count = min(count, len(frames))
                    if not count:
                        break
                    if planner is not None:
                        planner.frame_bytes = max(planner.frame_bytes, frames[0].nbytes)

                    stop = first + count
                    hand_boxes = [] if hand_boxes_out is not None else None
                    observations = [] if observations_out is not None else None
                    low_memory = planner is not None and planner.low_memory
                    failure = None
                    try:
                        if use_mask:
                            tokens = torch.stack([
                                self.extract_frame(
                                    frame, bboxes=bbox_xyxy[index].reshape(1, 4).numpy(),
                                    cam_int=K_all[index].reshape(1, 3, 3), use_mask=True,
                                    bbox_thr=bbox_thr, nms_thr=nms_thr,
                                )[0].to(torch.float32)
                                for index, frame in enumerate(frames[:count], first)
                            ])
                        else:
                            batch_masks = None
                            if masks is not None:
                                lo, hi = first - start_frame, stop - start_frame
                                if lo < 0 or hi > len(masks):
                                    raise ValueError(
                                        f"masks cover {len(masks)} frames but the SAM pass needs "
                                        f"frames {first}-{stop - 1} from start {start_frame}")
                                batch_masks = masks[lo:hi]
                            is_tail = (eof or done + count >= pbar_total)
                            can_pad_tail = (
                                is_hip and is_tail and masks is None and not _hand_boxes_only
                                and steady_batch > 0 and 0 < count < steady_batch
                                and (planner is None or planner.last_good >= steady_batch)
                            )
                            if can_pad_tail:
                                pad = steady_batch - count
                                run_frames = list(frames[:count]) + [frames[count - 1]] * pad
                                run_boxes = torch.cat(
                                    (bbox_xyxy[first:stop], bbox_xyxy[stop - 1 : stop].expand(pad, -1)),
                                    dim=0,
                                )
                                run_cams = torch.cat(
                                    (K_all[first:stop], K_all[stop - 1 : stop].expand(pad, -1, -1)),
                                    dim=0,
                                )
                                run_batch = steady_batch
                            else:
                                run_frames = frames[:count]
                                run_boxes = bbox_xyxy[first:stop]
                                run_cams = K_all[first:stop]
                                run_batch = count
                            hand_idx = hand_samples(first, count)
                            hand_count = run_batch if hand_idx is None else len(hand_idx)
                            tokens = self.extract_frames(
                                run_frames, run_boxes, run_cams,
                                frame_batch_size=run_batch,
                                use_gpu_preprocess=False if low_memory else use_gpu_preprocess,
                                hand_boxes_out=hand_boxes, hand_boxes_only=_hand_boxes_only,
                                merge_hands=(not low_memory and not (is_hip and 2 * hand_count > 16)),
                                hand_indices=hand_idx,
                                masks=batch_masks,
                                observations_out=observations,
                            )
                            if can_pad_tail:
                                tokens = tokens[:count]
                                if hand_boxes is not None:
                                    hand_boxes = [hb[:count] for hb in hand_boxes]
                                if observations is not None:
                                    observations = [
                                        {k: v[:count] for k, v in obs.items()}
                                        for obs in observations
                                    ]
                        tokens = tokens if _hand_boxes_only else tokens[:, :token_dim]
                        if output is None:
                            output = tokens.new_empty((pbar_total, *tokens.shape[1:]))
                        output[done:done + count].copy_(tokens)
                        del tokens
                    except (MemoryError, OSError, RuntimeError, cv2.error) as error:
                        failure = memory_error_resource(error) if planner is not None else None
                        if failure is None:
                            raise
                        if count == 1 and (failure == "ram" or low_memory or not can_split_hands):
                            raise SAMMemoryError(failure) from error
                    if failure:
                        # Retry the same decoded frames after the failed tensors have unwound.
                        self._body_tokens.clear()
                        self._hand_tokens.clear()
                        planner.retry(count, failure)
                        continue
                    if not (eof or done + count >= pbar_total):
                        steady_batch = max(steady_batch, count)
                    if planner is not None:
                        planner.observe(before, planner.snapshot(), count, hand_crops(count))
                        planner.record(count, before, succeeded=True)
                        if batch_cb is not None:
                            batch_cb(planner.info.copy())
                    if hand_boxes is not None:
                        hand_boxes_out.extend(hand_boxes)
                    if observations is not None:
                        observations_out.extend(observations)
                    del frames[:count]
                    done += count
                    _call_progress(progress_cb, "sam", done, pbar_total, "sam: running")
                    if done - last_logged >= 10 or done == pbar_total:
                        last_logged = done
                        elapsed = time.time() - t_start
                        fps = done / elapsed if elapsed > 0 else 0
                        eta = (pbar_total - done) / fps if fps > 0 else 0
                        now_str = datetime.datetime.now().strftime("%H:%M:%S")
                        print(
                            f"    [{now_str}] SAM extract: {done}/{pbar_total} "
                            f"({100 * done / pbar_total:.1f}%) "
                            f"| {elapsed:.1f}s elapsed, {fps:.2f} fps, ETA {eta:.1f}s"
                        )
            finally:
                stop_decode.set()
                decode_thread.join(timeout=2.0)
        finally:
            cap.release()
            if planner is not None:
                planner.close()

        if done == 0:
            raise ValueError(f"no frames extracted from video: {video_path}")
        stacked = output[:done]
        if sampled_frames is not None:
            keep = (sampled_frames - start_frame)[(sampled_frames - start_frame) < stacked.shape[0]]
            if keep.size == 0:
                raise ValueError("sparse hand sampling kept no frames")
            fill_hand_slots(stacked, keep, in_place=True)
            print(
                f"    [sam] sparse hands: decoded {keep.size}/{stacked.shape[0]} frames "
                f"(stride {hand_stride}), rest linearly interpolated"
            )
        _call_progress(progress_cb, "sam", done, pbar_total, "sam: done")
        return stacked

    def extract_video_hand_boxes(self, video_path, **kwargs) -> np.ndarray:
        """Recover original-frame left/right boxes without recomputing hand tokens."""
        return self.extract_video_tokens(video_path, _hand_boxes_only=True, **kwargs).numpy()

    @torch.no_grad()
    def scene_keypoints(self, image, boxes, intrinsics, joint_ids):
        """Observe several tracks in one source frame, in the same camera coordinates."""
        from sam_3d_body.data.utils.prepare_batch import prepare_batch

        device = torch.device(self.estimator.device)
        camera = torch.as_tensor(intrinsics, dtype=torch.float32).reshape(1, 3, 3)
        batch = prepare_batch(image, self.estimator.transform, boxes, cam_int=camera)
        batch = {key: value.to(device) for key, value in batch.items() if isinstance(value, Tensor)}
        model = self.estimator.model
        try:
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                model._initialize_batch(batch)
                output = model.forward_step(batch, decoder_type="body")["mhr"]
                return (output["pred_keypoints_3d"][:, joint_ids]
                        + output["pred_cam_t"][:, None, :]).float().cpu().numpy()
        finally:
            self._body_tokens.clear()
            self._hand_tokens.clear()

    # Debug: visualize SAM outputs to video
    def debug_sam_video(
        self,
        video_path: str,
        *,
        output_dir: str,
        bbox_xyxy: Optional[Tensor] = None,
        K_all: Optional[Tensor] = None,
        inference_type: str = "full",
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        motion_fps: int = 30,
        vis_stride: int = 1,
        max_vis_frames: Optional[int] = 300,
        save_video_name: str = "debug_sam_vis.mp4",
    ) -> str:
        """Render SAM 3D body estimation results on each frame and save as video."""
        if vis_stride < 1:
            raise ValueError(f"vis_stride must be >= 1, got {vis_stride}")
        os.makedirs(output_dir, exist_ok=True)

        visualize_sample_together = get_visualize_fn()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {video_path}")

        out_path = osp.join(output_dir, save_video_name)
        writer = None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Pad / crop bbox & K to match total_frames
        if bbox_xyxy is not None and K_all is not None:
            tf = total_frames if total_frames > 0 else 1
            bbox_xyxy = self._pad_crop(bbox_xyxy.detach().cpu().to(torch.float32), tf)
            K_all = self._pad_crop(K_all.detach().cpu().to(torch.float32), tf)

        i = 0
        written = 0
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if i % vis_stride != 0:
                    i += 1
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                if bbox_xyxy is not None and K_all is not None:
                    b = bbox_xyxy[i].reshape(1, 4)
                    cam_int = K_all[i].reshape(1, 3, 3)
                    _token, outputs = self.extract_frame(
                        frame_rgb,
                        bboxes=b,
                        bbox_thr=bbox_thr,
                        nms_thr=nms_thr,
                        use_mask=use_mask,
                        inference_type=inference_type,
                        is_vis=True,
                        cam_int=cam_int,
                    )
                else:
                    _token, outputs = self.extract_frame(
                        frame_rgb,
                        bbox_thr=bbox_thr,
                        nms_thr=nms_thr,
                        use_mask=use_mask,
                        inference_type=inference_type,
                        is_vis=True,
                    )

                if outputs:
                    rend = visualize_sample_together(frame_bgr, outputs, self.faces)
                    rend = np.clip(rend, 0, 255).astype(np.uint8)
                    if writer is None:
                        h, w = rend.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
                        writer = cv2.VideoWriter(out_path, fourcc, float(motion_fps), (w, h))
                    writer.write(rend)
                    written += 1
                    if max_vis_frames is not None and written >= max_vis_frames:
                        break

                i += 1
                if i % 100 == 0:
                    print(f">>> sam debug vis: {i}/{total_frames} frames, written={written}")
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        print(f">>> SAM debug saved: {out_path} ({written} frames)")
        return out_path


# Helper: progress callback (standalone)
def _call_progress(
    progress_cb: Optional[Callable],
    stage: str,
    current: int,
    total: Optional[int],
    message: str,
) -> None:
    """Invoke progress callback if provided."""
    if progress_cb is not None:
        progress_cb(stage, current, total, message)


def _select_backbone_precision(sam_model, device: torch.device) -> None:
    if sam_model.backbone_dtype != torch.bfloat16:
        return
    if device.type == "cpu":
        from .sam_cpu_backbone import cpu_backbone_supported

        if cpu_backbone_supported():
            print(" [sam3d] CPU: using BF16 for the SAM backbone")
            return
        dtype = torch.float32
    else:
        if supports_bf16(torch, device):
            return
        dtype = torch.float16
    print(f" [sam3d] {device}: using {dtype} for the SAM backbone")
    for tensor in (*sam_model.backbone.parameters(), *sam_model.backbone.buffers()):
        if tensor.dtype == torch.bfloat16:
            tensor.data = tensor.data.to(dtype)
    sam_model.backbone_dtype = dtype


def build_sam3d_extractor(device: torch.device, *, frame_batch_size=16,
                          use_gpu_preprocess=True, use_compile=None, load_device=None,
                          hand_stride=1, hand_seed=HAND_SAMPLE_SEED, cpu_backbone=False,
                          xpu_backbone_device=None) -> Sam3DTokenExtractor:
    from .sam_compile import enable_sam_compile, resolve_sam_compile

    device = torch.device(device)
    if xpu_backbone_device is not None:
        xpu_backbone_device = torch.device(xpu_backbone_device)
        if (xpu_backbone_device.type != "xpu" or device.type != "cpu" or cpu_backbone
                or (load_device is not None and torch.device(load_device).type != "cpu")):
            raise ValueError("Intel SAM uses an XPU encoder with CPU pose decoders")
        if use_compile:
            raise ValueError("SAM compilation is unavailable for the Intel runtime")
        use_compile = False
    compile_backbone = resolve_sam_compile(device, use_compile)
    paths = sam3d_paths()
    missing = missing_model_paths(paths)
    if missing:
        raise FileNotFoundError("SAM 3D Body 缺少文件：" + ", ".join(missing))
    checkpoint, _, mhr = paths

    sam_model, sam_cfg = load_sam_3d_body(
        checkpoint_path=str(checkpoint),
        mhr_path=str(mhr),
        device=load_device if load_device is not None else device,
    )
    xpu_backbone = None
    fp8_enabled = False
    if xpu_backbone_device is not None:
        from .sam_xpu_backbone import XPUSAMBackbone

        xpu_backbone = XPUSAMBackbone(sam_model.backbone, xpu_backbone_device, sam_model.backbone_dtype)
        sam_model.backbone = xpu_backbone
        # Leave CPU crop inputs in FP32 until the encoder converts them once.
        sam_model.backbone_dtype = torch.float32
    else:
        from flowhmr.hip_kernels import hip_fp8_enabled

        if not cpu_backbone and not compile_backbone and hip_fp8_enabled(device):
            from flowhmr.hip_kernels.fp8_dinov3 import apply_fp8_dinov3

            target_dev = torch.device(load_device) if load_device is not None else device
            fp8_enabled = apply_fp8_dinov3(sam_model, target_dev)
            if fp8_enabled:
                print(f" [sam3d] {device}: using native FP8 + HIP kernels for the SAM backbone", flush=True)
        if not fp8_enabled:
            _select_backbone_precision(sam_model, device)
    if cpu_backbone:
        from .sam_cpu_backbone import CPUSAMBackbone

        sam_model.backbone = CPUSAMBackbone(sam_model.backbone)
        print(f" [sam3d] Hybrid mode: CPU BF16 backbone ({sam_model.backbone.threads} threads), HIP decoders", flush=True)
    if compile_backbone:
        enable_sam_compile(sam_model, device)
    estimator = SAM3DBodyEstimator(sam_3d_body_model=sam_model, model_cfg=sam_cfg)
    return Sam3DTokenExtractor(estimator, frame_batch_size=frame_batch_size,
                               use_gpu_preprocess=use_gpu_preprocess and device.type == "cuda",
                               hand_stride=hand_stride, hand_seed=hand_seed,
                               fast_features=True,
                               cpu_backbone=cpu_backbone, xpu_backbone=xpu_backbone)


if __name__ == "__main__":
    import argparse
    from flowhmr.utils.runtime_video_processing import (
        VideoProcessor,
        build_human_detector,
    )

    parser = argparse.ArgumentParser(description="runtime_sam_features standalone test")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output-dir", default="output/sam_features_test", help="Output directory for debug artifacts")
    parser.add_argument("--max-frames", type=int, default=30, help="Max frames to process (for quick test)")
    args = parser.parse_args()

    video_path = args.video
    assert osp.exists(video_path), f"video not found: {video_path}"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Video meta
    meta = VideoProcessor.get_video_meta(video_path)
    print(f"[video_meta] {meta.width}x{meta.height}, {meta.fps:.1f}fps, {meta.total_frames} frames")

    # 2. Compute bboxes via VideoProcessor
    print("[bbox] Building YOLOX detector...")
    detector = build_human_detector(device)
    proc = VideoProcessor(detector=detector)
    bbox_xyxy = proc.compute_bboxes(video_path)
    print(f"[bbox] shape={tuple(bbox_xyxy.shape)}")

    # 3. Camera K
    K_all, _ = proc.compute_camera_K(video_path)
    print(f"[camera_K] shape={tuple(K_all.shape)}")

    # 4. Build SAM3D extractor
    print("[sam3d] Building SAM3D extractor...")
    sam_extractor = build_sam3d_extractor(device)
    print(f"[sam3d] OK on {device}")

    # 5. Extract video tokens
    feats = sam_extractor.extract_video_tokens(
        video_path,
        bbox_xyxy=bbox_xyxy,
        K_all=K_all,
        max_frames=args.max_frames,
    )
    print(f"[extract_video_tokens] shape={tuple(feats.shape)}  (T, body_1024 + lhand_1024 + rhand_1024)")

    # 6. Debug visualization
    os.makedirs(args.output_dir, exist_ok=True)
    vis_path = sam_extractor.debug_sam_video(
        video_path,
        output_dir=args.output_dir,
        bbox_xyxy=bbox_xyxy,
        K_all=K_all,
        max_vis_frames=args.max_frames,
    )
    print(f"[debug_sam_video] saved: {vis_path}")

    print("\n[DONE] All steps completed successfully.")
