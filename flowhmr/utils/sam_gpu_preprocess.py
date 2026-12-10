"""Device-side crops for the unmodified SAM 3D Body inference transforms.

Crop geometry still comes from SAM's own transforms. Pixel sampling reproduces
OpenCV's fixed-point INTER_LINEAR affine warp, including zero padding and uint8
rounding, rather than introducing the different sampling rules of grid_sample.
"""

import cv2
import numpy as np
import torch


def _crop_operations(transform):
    from sam_3d_body.data.transforms import (
        Compose,
        GetBBoxCenterScale,
        TopdownAffine,
        VisionTransformWrapper,
    )
    from torchvision.transforms import ToTensor

    operations = getattr(transform, "transforms", ())
    expected = (GetBBoxCenterScale, TopdownAffine, VisionTransformWrapper)
    if (
        type(transform) is not Compose
        or len(operations) != len(expected)
        or any(type(op) is not cls for op, cls in zip(operations, expected))
        or type(operations[-1].transform) is not ToTensor
    ):
        raise ValueError(
            "GPU SAM crops require Compose([GetBBoxCenterScale, "
            "TopdownAffine, VisionTransformWrapper(ToTensor())]); "
            "custom transforms must use the original CPU preprocessing."
        )
    return operations[:2]


def _warp_affine_rgb(image, matrices, size):
    """Return NCHW float32 crops with the same pixel scale as ToTensor."""
    out_width, out_height = size
    inverse = np.stack([cv2.invertAffineTransform(matrix) for matrix in matrices])
    inverse = torch.as_tensor(inverse, dtype=torch.float64, device=image.device)
    columns = torch.arange(out_width, dtype=torch.float64, device=image.device)
    rows = torch.arange(out_height, dtype=torch.float64, device=image.device)

    # OpenCV rounds the horizontal and vertical contributions separately at
    # 10 fractional bits, then looks up bilinear weights at 5 fractional bits.
    coordinates = []
    for axis in range(2):
        horizontal = torch.round(inverse[:, axis, 0, None] * columns * 1024)
        vertical = torch.round(
            (inverse[:, axis, 1, None] * rows + inverse[:, axis, 2, None]) * 1024
        )
        coordinates.append(
            (horizontal.long()[:, None, :] + vertical.long()[:, :, None] + 16) >> 5
        )
    source_x, source_y = coordinates
    x0, y0 = source_x >> 5, source_y >> 5
    fraction_x, fraction_y = source_x & 31, source_y & 31

    source_height, source_width = image.shape[:2]
    source_pixels = image.reshape(-1, 3)
    accumulated = torch.zeros(
        (*source_x.shape, 3), dtype=torch.int32, device=image.device
    )
    for dy in (0, 1):
        y = y0 + dy
        weight_y = fraction_y if dy else 32 - fraction_y
        for dx in (0, 1):
            x = x0 + dx
            inside = (x >= 0) & (x < source_width) & (y >= 0) & (y < source_height)
            indices = y.clamp(0, source_height - 1) * source_width
            indices = indices + x.clamp(0, source_width - 1)
            weights = weight_y * (fraction_x if dx else 32 - fraction_x) * inside
            accumulated.add_(source_pixels[indices].int() * weights[..., None].int())

    # Quantize before scaling: directly interpolating float images would produce
    # different network inputs from the released uint8 OpenCV preprocessing.
    crops = ((accumulated + 512) >> 10).to(torch.uint8)
    return crops.permute(0, 3, 1, 2).contiguous().float().div_(255.0)


@torch.no_grad()
def prepare_gpu_batch(image, boxes, camera, transform):
    """Prepare SAM's (1, N, ...) batch on the RGB image tensor's device.

    ``image`` is an HWC uint8 tensor; ``boxes`` contains N xyxy boxes in this
    image's coordinates. The caller must flip the image and boxes together for
    the left hand, as in the original SAM inference. ``camera`` is (1, 3, 3) or
    (3, 3). No image normalization is applied here: SAM's data_preprocess handles
    it. Segmentation masks are absent, matching prepare_batch without masks.
    """
    if not isinstance(image, torch.Tensor) or (
        image.dtype != torch.uint8
        or image.ndim != 3
        or image.shape[-1] != 3
        or min(image.shape[:2]) == 0
    ):
        raise ValueError("image must be a nonempty HWC RGB uint8 tensor")
    operations = _crop_operations(transform)
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not len(boxes):
        raise ValueError("boxes must have shape (N, 4) with at least one person")
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("boxes must be finite xyxy boxes with positive width and height")
    camera = torch.as_tensor(camera, dtype=torch.float32, device=image.device)
    if camera.shape not in ((3, 3), (1, 3, 3)):
        raise ValueError("camera must have shape (3, 3) or (1, 3, 3)")

    geometry = []
    for box in boxes:
        item = {"bbox": box.copy(), "bbox_format": "xyxy"}
        for operation in operations:
            item = operation(item)
        geometry.append(item)
    width, height = map(int, geometry[0]["input_size"])
    if width <= 0 or height <= 0:
        raise ValueError("SAM crop output dimensions must be positive")

    batch = {
        key: torch.as_tensor(
            np.stack([item[key] for item in geometry]),
            dtype=torch.float32,
            device=image.device,
        ).unsqueeze(0)
        for key in ("bbox", "bbox_center", "bbox_scale", "affine_trans")
    }
    batch["img"] = _warp_affine_rgb(
        image, [item["affine_trans"] for item in geometry], (width, height)
    ).unsqueeze(0)
    count = len(boxes)
    for name, dimensions in (
        ("img_size", (width, height)),
        ("ori_img_size", (image.shape[1], image.shape[0])),
    ):
        batch[name] = torch.tensor(
            dimensions, dtype=torch.float32, device=image.device
        ).expand(1, count, 2)
    batch["mask"] = torch.zeros(
        (1, count, 1, height, width), dtype=torch.float32, device=image.device
    )
    batch["mask_score"] = torch.zeros((1, count), dtype=torch.float32, device=image.device)
    batch["person_valid"] = torch.ones((1, count), dtype=torch.float32, device=image.device)
    batch["cam_int"] = camera.reshape(1, 3, 3)
    return batch


def _fix_aspect_ratio_batch(bbox_scale: np.ndarray, aspect_ratio: float) -> np.ndarray:
    w, h = np.hsplit(bbox_scale, [1])
    return np.where(
        w > h * aspect_ratio,
        np.hstack([w, w / aspect_ratio]),
        np.hstack([h * aspect_ratio, h]),
    )


def _vectorize_crop_geometry(boxes_np: np.ndarray, operations):
    """Vectorized GetBBoxCenterScale + TopdownAffine matching CPU ops bit-for-bit."""
    op_cs, op_affine = operations
    padding = op_cs.padding
    width, height = map(int, op_affine.input_size)
    if width <= 0 or height <= 0:
        raise ValueError("SAM crop output dimensions must be positive")

    x1, y1, x2, y2 = np.hsplit(boxes_np, [1, 2, 3])
    center = np.hstack([x1 + x2, y1 + y2]) * 0.5
    scale = np.hstack([x2 - x1, y2 - y1]) * padding

    aspect_ratio = op_affine.aspect_ratio
    if op_affine.fix_square:
        sq = (scale[:, 0] == scale[:, 1])[:, None]
        scale_rect = _fix_aspect_ratio_batch(
            _fix_aspect_ratio_batch(scale, aspect_ratio), width / height
        )
        scale = np.where(sq, scale, scale_rect)
    else:
        scale = _fix_aspect_ratio_batch(
            _fix_aspect_ratio_batch(scale, aspect_ratio), width / height
        )

    n_crops = len(boxes_np)
    if op_affine.use_udp:
        input_size = (center * 2).astype(np.float64)
        scale64 = scale.astype(np.float64)
        sx = (width - 1) / scale64[:, 0]
        sy = (height - 1) / scale64[:, 1]
        warp_mat = np.zeros((n_crops, 2, 3), dtype=np.float32)
        warp_mat[:, 0, 0] = sx
        warp_mat[:, 0, 2] = sx * (-0.5 * input_size[:, 0] + 0.5 * scale64[:, 0])
        warp_mat[:, 1, 1] = sy
        warp_mat[:, 1, 2] = sy * (-0.5 * input_size[:, 1] + 0.5 * scale64[:, 1])
    else:
        src = np.zeros((n_crops, 3, 2), dtype=np.float32)
        src[:, 0, :] = center
        src[:, 1, 0] = center[:, 0]
        src[:, 1, 1] = center[:, 1] + (scale[:, 0] * np.float64(-0.5))
        d_src = src[:, 0, :] - src[:, 1, :]
        src[:, 2, 0] = src[:, 1, 0] - d_src[:, 1]
        src[:, 2, 1] = src[:, 1, 1] + d_src[:, 0]

        dst = np.zeros((3, 2), dtype=np.float32)
        dst[0, :] = [width * 0.5, height * 0.5]
        dst[1, :] = [width * 0.5, height * 0.5 + width * -0.5]
        d_dst = dst[0, :] - dst[1, :]
        dst[2, :] = [dst[1, 0] - d_dst[1], dst[1, 1] + d_dst[0]]

        warp_mat = np.stack(
            [cv2.getAffineTransform(src_i, dst) for src_i in src],
            axis=0,
        )

    inv_dtype = np.float32 if warp_mat.dtype == np.float32 else np.float64
    a = warp_mat[:, 0, 0].astype(inv_dtype, copy=False)
    b = warp_mat[:, 0, 1].astype(inv_dtype, copy=False)
    tx = warp_mat[:, 0, 2].astype(inv_dtype, copy=False)
    c = warp_mat[:, 1, 0].astype(inv_dtype, copy=False)
    d = warp_mat[:, 1, 1].astype(inv_dtype, copy=False)
    ty = warp_mat[:, 1, 2].astype(inv_dtype, copy=False)
    one = inv_dtype(1.0)
    zero = inv_dtype(0.0)
    det = a * d - b * c
    inv_det = np.where(det != zero, one / det, zero)
    a11 = d * inv_det
    a12 = b * (-inv_det)
    a21 = c * (-inv_det)
    a22 = a * inv_det
    inv_mats = np.empty((n_crops, 6), dtype=np.float64)
    inv_mats[:, 0] = a11
    inv_mats[:, 1] = a12
    inv_mats[:, 2] = -a11 * tx - a12 * ty
    inv_mats[:, 3] = a21
    inv_mats[:, 4] = a22
    inv_mats[:, 5] = -a21 * tx - a22 * ty

    return (
        width,
        height,
        center.astype(np.float32, copy=False),
        scale.astype(np.float32, copy=False),
        warp_mat,
        inv_mats,
    )


@torch.no_grad()
def prepare_gpu_batch_multi(
    frames_u8: torch.Tensor,
    frame_indices,
    boxes,
    cameras,
    transform,
    flip_flags=None,
):
    """Prepare a multi-frame SAM batch on GPU using the batched HIP affine warp kernel."""
    if not isinstance(frames_u8, torch.Tensor) or (
        frames_u8.dtype != torch.uint8
        or frames_u8.ndim != 4
        or frames_u8.shape[-1] != 3
        or min(frames_u8.shape[:3]) == 0
    ):
        raise ValueError("frames_u8 must be a nonempty (F, H, W, 3) RGB uint8 tensor")
    device = frames_u8.device
    operations = _crop_operations(transform)

    boxes_np = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    n_crops = len(boxes_np)
    if n_crops == 0:
        raise ValueError("boxes must contain at least one crop")
    if not np.isfinite(boxes_np).all() or np.any(boxes_np[:, 2:] <= boxes_np[:, :2]):
        raise ValueError("boxes must be finite xyxy boxes with positive width and height")

    frame_idx_np = np.asarray(frame_indices, dtype=np.int32).reshape(-1)
    if len(frame_idx_np) != n_crops:
        raise ValueError("frame_indices length must match boxes")
    if frame_idx_np.min() < 0 or frame_idx_np.max() >= frames_u8.shape[0]:
        raise ValueError("frame_indices out of bounds for frames_u8")

    cameras_t = (
        cameras.to(device=device, dtype=torch.float32)
        if isinstance(cameras, torch.Tensor)
        else torch.as_tensor(np.asarray(cameras, dtype=np.float32), dtype=torch.float32, device=device)
    )
    if cameras_t.shape == (3, 3):
        cameras_t = cameras_t.unsqueeze(0).expand(n_crops, 3, 3)
    elif cameras_t.shape != (n_crops, 3, 3):
        cameras_t = cameras_t.reshape(n_crops, 3, 3)

    width, height, center_np, scale_np, warp_mat, inv_mats = _vectorize_crop_geometry(
        boxes_np, operations
    )

    batch = {
        "bbox": torch.as_tensor(np.ascontiguousarray(boxes_np), dtype=torch.float32, device=device).unsqueeze(1),
        "bbox_center": torch.as_tensor(np.ascontiguousarray(center_np), dtype=torch.float32, device=device).unsqueeze(1),
        "bbox_scale": torch.as_tensor(np.ascontiguousarray(scale_np), dtype=torch.float32, device=device).unsqueeze(1),
        "affine_trans": torch.as_tensor(np.ascontiguousarray(warp_mat), dtype=torch.float32, device=device).unsqueeze(1),
    }

    use_hip = False
    if device.type == "cuda":
        from flowhmr.hip_kernels import hip_kernels_enabled

        use_hip = hip_kernels_enabled(device)

    if use_hip:
        from flowhmr.hip_kernels.kernels import launch_fused_warp_affine_rgb_fp32

        out_crops = torch.empty((n_crops, 3, height, width), dtype=torch.float32, device=device)
        idx_t = torch.as_tensor(np.ascontiguousarray(frame_idx_np), dtype=torch.int32, device=device)
        inv_t = torch.as_tensor(np.ascontiguousarray(inv_mats), dtype=torch.float64, device=device)
        if flip_flags is not None:
            flip_np = np.asarray(flip_flags, dtype=np.uint8).reshape(-1)
            flip_t = (
                torch.as_tensor(np.ascontiguousarray(flip_np), dtype=torch.uint8, device=device)
                if np.any(flip_np)
                else None
            )
        else:
            flip_t = None
        launch_fused_warp_affine_rgb_fp32(
            frames_u8.contiguous(), idx_t, flip_t, inv_t, out_crops
        )
    else:
        flips = (
            np.asarray(flip_flags, dtype=bool).reshape(-1)
            if flip_flags is not None
            else np.zeros((n_crops,), dtype=bool)
        )
        pieces = []
        for crop_i in range(n_crops):
            img = frames_u8[int(frame_idx_np[crop_i])]
            if flips[crop_i]:
                img = img.flip(1)
            pieces.append(_warp_affine_rgb(img, [warp_mat[crop_i]], (width, height)))
        out_crops = torch.cat(pieces, dim=0)

    src_h, src_w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    batch["img"] = out_crops.unsqueeze(1)
    batch["img_size"] = torch.tensor(
        (width, height), dtype=torch.float32, device=device
    ).expand(n_crops, 1, 2)
    batch["ori_img_size"] = torch.tensor(
        (src_w, src_h), dtype=torch.float32, device=device
    ).expand(n_crops, 1, 2)
    batch["mask"] = torch.zeros(
        (n_crops, 1, 1, height, width), dtype=torch.float32, device=device
    )
    batch["mask_score"] = torch.zeros((n_crops, 1), dtype=torch.float32, device=device)
    batch["person_valid"] = torch.ones((n_crops, 1), dtype=torch.float32, device=device)
    batch["cam_int"] = cameras_t
    return batch
