from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wan_video_dit import flash_attention, modulate, rope_apply
from dido.utils.logging_config import get_logger

logger = get_logger(__name__)


_DEFAULT_LEFT_SOFT_POOL_DYNAMIC_ANCHORS = (
    0.00,
    0.10,
    0.20,
    0.30,
    0.45,
    0.55,
    0.65,
    0.70,
    0.75,
    0.80,
    0.84,
    0.88,
    0.91,
    0.94,
    0.96,
    0.98,
    1.00,
    1.00,
    1.00,
    1.00,
)
_DEFAULT_RIGHT_SOFT_POOL_DYNAMIC_ANCHORS = (
    0.00,
    0.00,
    0.02,
    0.05,
    0.10,
    0.18,
    0.30,
    0.45,
    0.60,
    0.75,
    0.90,
    1.00,
)


def _soft_pool_dynamic_anchors(
    *,
    camera_idx: int,
    pool_tokens: int,
    left_anchors: tuple[float, ...] | None,
    right_anchors: tuple[float, ...] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if camera_idx == 0:
        anchors = left_anchors or _DEFAULT_LEFT_SOFT_POOL_DYNAMIC_ANCHORS
    elif camera_idx == 1:
        anchors = right_anchors or _DEFAULT_RIGHT_SOFT_POOL_DYNAMIC_ANCHORS
    else:
        raise ValueError("Default soft-pool dynamic anchors are only defined for two-camera inputs.")
    if len(anchors) != int(pool_tokens):
        raise ValueError(
            "Soft-pool dynamic anchor count must match `soft_pool_tokens_per_camera`: "
            f"camera={camera_idx}, anchors={len(anchors)}, pool_tokens={pool_tokens}."
        )
    return torch.tensor(anchors, device=device, dtype=dtype)


def _soft_pool_spatial_anchors(
    *,
    grid_h: int,
    grid_w: int,
    pool_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    total_tokens = int(grid_h) * int(grid_w)
    if pool_tokens <= 0:
        raise ValueError(f"`pool_tokens` must be positive, got {pool_tokens}.")
    if pool_tokens > total_tokens:
        raise ValueError(
            f"`pool_tokens` cannot exceed camera token count {total_tokens}, got {pool_tokens}."
        )
    flat_idx = torch.linspace(0, total_tokens - 1, steps=pool_tokens, device=device)
    flat_idx = flat_idx.round().to(torch.long)
    y = torch.div(flat_idx, int(grid_w), rounding_mode="floor").to(dtype=dtype)
    x = (flat_idx % int(grid_w)).to(dtype=dtype)
    if grid_h > 1:
        y = y / float(grid_h - 1)
    else:
        y = torch.zeros_like(y)
    if grid_w > 1:
        x = x / float(grid_w - 1)
    else:
        x = torch.zeros_like(x)
    return torch.stack((y, x), dim=-1)


def _soft_pool_token_coords(
    *,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    y = torch.arange(grid_h, device=device, dtype=dtype)
    x = torch.arange(grid_w, device=device, dtype=dtype)
    if grid_h > 1:
        y = y / float(grid_h - 1)
    else:
        y = torch.zeros_like(y)
    if grid_w > 1:
        x = x / float(grid_w - 1)
    else:
        x = torch.zeros_like(x)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)


def _region_dynamic_anchors(
    *,
    region: dict,
    pool_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    anchors = region.get("dynamic_anchors", None)
    if anchors is None:
        anchors_tensor = torch.linspace(0.0, 1.0, steps=int(pool_tokens), device=device, dtype=dtype)
    else:
        anchors_tensor = torch.tensor([float(x) for x in anchors], device=device, dtype=dtype)
    if int(anchors_tensor.numel()) != int(pool_tokens):
        raise ValueError(
            "`soft_pool_regions[*].dynamic_anchors` length must match `tokens`: "
            f"region={region.get('name', '<unnamed>')!r}, anchors={int(anchors_tensor.numel())}, "
            f"tokens={int(pool_tokens)}."
        )
    return anchors_tensor


def _normalize_soft_pool_regions(
    regions,
    *,
    grid_h: int,
    grid_w: int,
) -> tuple[dict, ...]:
    if regions is None:
        return ()
    normalized = []
    for idx, region in enumerate(regions):
        name = str(region.get("name", f"region{idx}"))
        row_start = int(region["row_start"])
        row_end = int(region["row_end"])
        col_start = int(region["col_start"])
        col_end = int(region["col_end"])
        tokens = int(region["tokens"])
        if row_start < 0 or row_end > grid_h or row_start >= row_end:
            raise ValueError(
                f"Invalid soft-pool region rows for {name!r}: "
                f"[{row_start},{row_end}) with grid_h={grid_h}."
            )
        if col_start < 0 or col_end > grid_w or col_start >= col_end:
            raise ValueError(
                f"Invalid soft-pool region cols for {name!r}: "
                f"[{col_start},{col_end}) with grid_w={grid_w}."
            )
        max_tokens = (row_end - row_start) * (col_end - col_start)
        if tokens <= 0 or tokens > max_tokens:
            raise ValueError(
                f"`tokens` for soft-pool region {name!r} must be in [1,{max_tokens}], got {tokens}."
            )
        normalized_region = {
            "name": name,
            "row_start": row_start,
            "row_end": row_end,
            "col_start": col_start,
            "col_end": col_end,
            "tokens": tokens,
        }
        if region.get("dynamic_anchors", None) is not None:
            normalized_region["dynamic_anchors"] = tuple(float(x) for x in region["dynamic_anchors"])
        normalized.append(normalized_region)
    return tuple(normalized)


def _soft_pool_video_kv_for_action_regions(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    soft_pool_regions,
    soft_pool_temperature: float,
    soft_pool_dynamic_weight: float,
    soft_pool_spatial_weight: float,
    soft_pool_dynamic_sigma: float,
    soft_pool_spatial_sigma: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | float | str]]:
    if k.shape != v.shape:
        raise ValueError(f"K/V shape mismatch: k={tuple(k.shape)} v={tuple(v.shape)}")
    if k.ndim != 3:
        raise ValueError(f"K/V must be [B,S,D], got {tuple(k.shape)}")
    object_token_count = int(object_token_count)
    num_frames = int(num_frames)
    grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
    soft_pool_temperature = float(soft_pool_temperature)
    soft_pool_dynamic_weight = float(soft_pool_dynamic_weight)
    soft_pool_spatial_weight = float(soft_pool_spatial_weight)
    soft_pool_dynamic_sigma = float(soft_pool_dynamic_sigma)
    soft_pool_spatial_sigma = float(soft_pool_spatial_sigma)
    eps = float(eps)
    if object_token_count < 0:
        raise ValueError(f"`object_token_count` must be non-negative, got {object_token_count}")
    if num_frames <= 0:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}")
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"`grid_hw` must be positive, got {grid_hw}")
    if soft_pool_temperature <= 0:
        raise ValueError(f"`soft_pool_temperature` must be positive, got {soft_pool_temperature}.")
    if soft_pool_dynamic_sigma <= 0:
        raise ValueError(f"`soft_pool_dynamic_sigma` must be positive, got {soft_pool_dynamic_sigma}.")
    if soft_pool_spatial_sigma <= 0:
        raise ValueError(f"`soft_pool_spatial_sigma` must be positive, got {soft_pool_spatial_sigma}.")
    if eps <= 0:
        raise ValueError(f"`eps` must be positive, got {eps}.")
    regions = _normalize_soft_pool_regions(soft_pool_regions, grid_h=grid_h, grid_w=grid_w)
    if not regions:
        raise ValueError("`soft_pool_regions` must contain at least one region when provided.")

    tokens_per_frame = grid_h * grid_w
    expected_seq_len = object_token_count + num_frames * tokens_per_frame
    if k.shape[1] != expected_seq_len:
        raise ValueError(
            "Video K/V seq len mismatch for region soft pool: "
            f"got {k.shape[1]}, expected {expected_seq_len} "
            f"(object={object_token_count}, frames={num_frames}, grid={grid_h}x{grid_w})."
        )

    keep_k = [k[:, : object_token_count + tokens_per_frame]]
    keep_v = [v[:, : object_token_count + tokens_per_frame]]
    future_pool_tokens_per_frame = int(sum(int(region["tokens"]) for region in regions))
    if num_frames == 1:
        merged_k = torch.cat(keep_k, dim=1)
        merged_v = torch.cat(keep_v, dim=1)
        return merged_k, merged_v, {
            "mode": "dynamic_stratified_spatial_soft_pool",
            "region_mode": "explicit_regions",
            "original_seq_len": int(k.shape[1]),
            "merged_seq_len": int(merged_k.shape[1]),
            "object_tokens": object_token_count,
            "current_tokens": tokens_per_frame,
            "future_frames": 0,
            "future_soft_pool_tokens_per_frame": 0,
            "region_count": len(regions),
            "soft_pool_temperature": soft_pool_temperature,
            "soft_pool_dynamic_weight": soft_pool_dynamic_weight,
            "soft_pool_spatial_weight": soft_pool_spatial_weight,
        }

    batch_size, _, dim = k.shape
    video_v = v[:, object_token_count:].reshape(batch_size, num_frames, tokens_per_frame, dim)
    current_v_hw = video_v[:, 0].reshape(batch_size, grid_h, grid_w, dim)
    dynamic_sigma_sq = soft_pool_dynamic_sigma * soft_pool_dynamic_sigma
    spatial_sigma_sq = soft_pool_spatial_sigma * soft_pool_spatial_sigma

    region_cache = {}
    for idx, region in enumerate(regions):
        region_h = int(region["row_end"]) - int(region["row_start"])
        region_w = int(region["col_end"]) - int(region["col_start"])
        pool_tokens = int(region["tokens"])
        region_cache[idx] = {
            "token_coords": _soft_pool_token_coords(
                grid_h=region_h,
                grid_w=region_w,
                device=k.device,
                dtype=k.dtype,
            ),
            "spatial_anchors": _soft_pool_spatial_anchors(
                grid_h=region_h,
                grid_w=region_w,
                pool_tokens=pool_tokens,
                device=k.device,
                dtype=k.dtype,
            ),
            "dynamic_anchors": _region_dynamic_anchors(
                region=region,
                pool_tokens=pool_tokens,
                device=k.device,
                dtype=k.dtype,
            ),
        }

    for frame_idx in range(1, num_frames):
        start = object_token_count + frame_idx * tokens_per_frame
        end = start + tokens_per_frame
        frame_k_hw = k[:, start:end].reshape(batch_size, grid_h, grid_w, dim)
        frame_v_hw = v[:, start:end].reshape(batch_size, grid_h, grid_w, dim)
        future_v_hw = video_v[:, frame_idx].reshape(batch_size, grid_h, grid_w, dim)
        dyn_hw = (future_v_hw - current_v_hw).abs().mean(dim=-1)

        for idx, region in enumerate(regions):
            row_start = int(region["row_start"])
            row_end = int(region["row_end"])
            col_start = int(region["col_start"])
            col_end = int(region["col_end"])
            pool_tokens = int(region["tokens"])
            region_tokens = (row_end - row_start) * (col_end - col_start)
            region_k = frame_k_hw[:, row_start:row_end, col_start:col_end].reshape(batch_size, region_tokens, dim)
            region_v = frame_v_hw[:, row_start:row_end, col_start:col_end].reshape(batch_size, region_tokens, dim)
            dyn_region = dyn_hw[:, row_start:row_end, col_start:col_end].reshape(batch_size, region_tokens)
            dyn_min = dyn_region.amin(dim=1, keepdim=True)
            dyn_max = dyn_region.amax(dim=1, keepdim=True)
            dyn_norm = (dyn_region - dyn_min) / (dyn_max - dyn_min + eps)

            cached = region_cache[idx]
            dynamic_anchors = cached["dynamic_anchors"].view(1, pool_tokens, 1)
            dynamic_affinity = -((dyn_norm.unsqueeze(1) - dynamic_anchors) ** 2) / dynamic_sigma_sq
            token_coords = cached["token_coords"]
            spatial_anchors = cached["spatial_anchors"]
            spatial_distance = ((token_coords.unsqueeze(0) - spatial_anchors.unsqueeze(1)) ** 2).sum(dim=-1)
            spatial_affinity = -spatial_distance.unsqueeze(0) / spatial_sigma_sq

            logits = (
                soft_pool_dynamic_weight * dynamic_affinity
                + soft_pool_spatial_weight * spatial_affinity
            ) / soft_pool_temperature
            weights = torch.softmax(logits, dim=-1)
            keep_k.append(torch.bmm(weights, region_k))
            keep_v.append(torch.bmm(weights, region_v))

    merged_k = torch.cat(keep_k, dim=1)
    merged_v = torch.cat(keep_v, dim=1)
    return merged_k, merged_v, {
        "mode": "dynamic_stratified_spatial_soft_pool",
        "region_mode": "explicit_regions",
        "original_seq_len": int(k.shape[1]),
        "merged_seq_len": int(merged_k.shape[1]),
        "object_tokens": object_token_count,
        "current_tokens": tokens_per_frame,
        "future_frames": num_frames - 1,
        "future_soft_pool_tokens_per_frame": future_pool_tokens_per_frame,
        "region_count": len(regions),
        "soft_pool_temperature": soft_pool_temperature,
        "soft_pool_dynamic_weight": soft_pool_dynamic_weight,
        "soft_pool_spatial_weight": soft_pool_spatial_weight,
    }


def soft_pool_video_kv_for_action(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    camera_split_cols: tuple[int, ...],
    soft_pool_tokens_per_camera: tuple[int, ...],
    soft_pool_temperature: float,
    soft_pool_dynamic_weight: float,
    soft_pool_spatial_weight: float,
    soft_pool_dynamic_sigma: float,
    soft_pool_spatial_sigma: float,
    soft_pool_left_dynamic_anchors: tuple[float, ...] | None = None,
    soft_pool_right_dynamic_anchors: tuple[float, ...] | None = None,
    soft_pool_regions=None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | float]]:
    """Differentiably compress future-frame video K/V with dynamic/spatial soft pools.

    Layout contract is `[object prefix] + [frame0 patches] + [future frame patches]`.
    Object prefix and frame0 patches are kept exactly. For every future frame and
    camera, all camera tokens are softly pooled into a fixed number of summary
    tokens using dynamic anchors plus deterministic spatial anchors.
    """
    if soft_pool_regions is not None:
        return _soft_pool_video_kv_for_action_regions(
            k,
            v,
            object_token_count=object_token_count,
            num_frames=num_frames,
            grid_hw=grid_hw,
            soft_pool_regions=soft_pool_regions,
            soft_pool_temperature=soft_pool_temperature,
            soft_pool_dynamic_weight=soft_pool_dynamic_weight,
            soft_pool_spatial_weight=soft_pool_spatial_weight,
            soft_pool_dynamic_sigma=soft_pool_dynamic_sigma,
            soft_pool_spatial_sigma=soft_pool_spatial_sigma,
            eps=eps,
        )
    if k.shape != v.shape:
        raise ValueError(f"K/V shape mismatch: k={tuple(k.shape)} v={tuple(v.shape)}")
    if k.ndim != 3:
        raise ValueError(f"K/V must be [B,S,D], got {tuple(k.shape)}")
    object_token_count = int(object_token_count)
    num_frames = int(num_frames)
    grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
    camera_split_cols = tuple(int(x) for x in camera_split_cols)
    soft_pool_tokens_per_camera = tuple(int(x) for x in soft_pool_tokens_per_camera)
    soft_pool_temperature = float(soft_pool_temperature)
    soft_pool_dynamic_weight = float(soft_pool_dynamic_weight)
    soft_pool_spatial_weight = float(soft_pool_spatial_weight)
    soft_pool_dynamic_sigma = float(soft_pool_dynamic_sigma)
    soft_pool_spatial_sigma = float(soft_pool_spatial_sigma)
    eps = float(eps)

    if object_token_count < 0:
        raise ValueError(f"`object_token_count` must be non-negative, got {object_token_count}")
    if num_frames <= 0:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}")
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"`grid_hw` must be positive, got {grid_hw}")
    if len(camera_split_cols) != len(soft_pool_tokens_per_camera):
        raise ValueError(
            "`camera_split_cols` and `soft_pool_tokens_per_camera` length mismatch: "
            f"{len(camera_split_cols)} vs {len(soft_pool_tokens_per_camera)}."
        )
    if sum(camera_split_cols) != grid_w:
        raise ValueError(f"`camera_split_cols` must sum to grid_w={grid_w}, got {camera_split_cols}.")
    if soft_pool_temperature <= 0:
        raise ValueError(f"`soft_pool_temperature` must be positive, got {soft_pool_temperature}.")
    if soft_pool_dynamic_sigma <= 0:
        raise ValueError(f"`soft_pool_dynamic_sigma` must be positive, got {soft_pool_dynamic_sigma}.")
    if soft_pool_spatial_sigma <= 0:
        raise ValueError(f"`soft_pool_spatial_sigma` must be positive, got {soft_pool_spatial_sigma}.")
    if eps <= 0:
        raise ValueError(f"`eps` must be positive, got {eps}.")

    tokens_per_frame = grid_h * grid_w
    expected_seq_len = object_token_count + num_frames * tokens_per_frame
    if k.shape[1] != expected_seq_len:
        raise ValueError(
            "Video K/V seq len mismatch for soft pool: "
            f"got {k.shape[1]}, expected {expected_seq_len} "
            f"(object={object_token_count}, frames={num_frames}, grid={grid_h}x{grid_w})."
        )
    for cam_idx, (cols, pool_tokens) in enumerate(zip(camera_split_cols, soft_pool_tokens_per_camera)):
        if cols <= 0:
            raise ValueError(f"`camera_split_cols[{cam_idx}]` must be positive, got {cols}.")
        max_cam_tokens = grid_h * cols
        if pool_tokens <= 0 or pool_tokens > max_cam_tokens:
            raise ValueError(
                f"`soft_pool_tokens_per_camera[{cam_idx}]` must be in [1,{max_cam_tokens}], got {pool_tokens}."
            )

    keep_k = [k[:, : object_token_count + tokens_per_frame]]
    keep_v = [v[:, : object_token_count + tokens_per_frame]]
    if num_frames == 1:
        merged_k = torch.cat(keep_k, dim=1)
        merged_v = torch.cat(keep_v, dim=1)
        return merged_k, merged_v, {
            "mode": "dynamic_stratified_spatial_soft_pool",
            "original_seq_len": int(k.shape[1]),
            "merged_seq_len": int(merged_k.shape[1]),
            "object_tokens": object_token_count,
            "current_tokens": tokens_per_frame,
            "future_frames": 0,
            "future_soft_pool_tokens_per_frame": 0,
            "camera_quotas": 1,
            "soft_pool_temperature": soft_pool_temperature,
            "soft_pool_dynamic_weight": soft_pool_dynamic_weight,
            "soft_pool_spatial_weight": soft_pool_spatial_weight,
        }

    batch_size, _, dim = k.shape
    video_v = v[:, object_token_count:].reshape(batch_size, num_frames, tokens_per_frame, dim)
    current_v_hw = video_v[:, 0].reshape(batch_size, grid_h, grid_w, dim)
    token_coords_by_width: dict[int, torch.Tensor] = {}
    spatial_anchors_by_camera: dict[int, torch.Tensor] = {}
    dynamic_anchors_by_camera: dict[int, torch.Tensor] = {}

    for cam_idx, (cols, pool_tokens) in enumerate(zip(camera_split_cols, soft_pool_tokens_per_camera)):
        token_coords_by_width[cols] = _soft_pool_token_coords(
            grid_h=grid_h,
            grid_w=cols,
            device=k.device,
            dtype=k.dtype,
        )
        spatial_anchors_by_camera[cam_idx] = _soft_pool_spatial_anchors(
            grid_h=grid_h,
            grid_w=cols,
            pool_tokens=pool_tokens,
            device=k.device,
            dtype=k.dtype,
        )
        dynamic_anchors_by_camera[cam_idx] = _soft_pool_dynamic_anchors(
            camera_idx=cam_idx,
            pool_tokens=pool_tokens,
            left_anchors=soft_pool_left_dynamic_anchors,
            right_anchors=soft_pool_right_dynamic_anchors,
            device=k.device,
            dtype=k.dtype,
        )

    future_pool_tokens_per_frame = int(sum(soft_pool_tokens_per_camera))
    dynamic_sigma_sq = soft_pool_dynamic_sigma * soft_pool_dynamic_sigma
    spatial_sigma_sq = soft_pool_spatial_sigma * soft_pool_spatial_sigma
    for frame_idx in range(1, num_frames):
        start = object_token_count + frame_idx * tokens_per_frame
        end = start + tokens_per_frame
        frame_k_hw = k[:, start:end].reshape(batch_size, grid_h, grid_w, dim)
        frame_v_hw = v[:, start:end].reshape(batch_size, grid_h, grid_w, dim)
        future_v_hw = video_v[:, frame_idx].reshape(batch_size, grid_h, grid_w, dim)
        dyn_hw = (future_v_hw - current_v_hw).abs().mean(dim=-1)

        col_start = 0
        for cam_idx, (cols, pool_tokens) in enumerate(zip(camera_split_cols, soft_pool_tokens_per_camera)):
            col_end = col_start + cols
            cam_tokens = grid_h * cols
            cam_k = frame_k_hw[:, :, col_start:col_end].reshape(batch_size, cam_tokens, dim)
            cam_v = frame_v_hw[:, :, col_start:col_end].reshape(batch_size, cam_tokens, dim)
            dyn_cam = dyn_hw[:, :, col_start:col_end].reshape(batch_size, cam_tokens)
            dyn_min = dyn_cam.amin(dim=1, keepdim=True)
            dyn_max = dyn_cam.amax(dim=1, keepdim=True)
            dyn_norm = (dyn_cam - dyn_min) / (dyn_max - dyn_min + eps)

            dynamic_anchors = dynamic_anchors_by_camera[cam_idx].view(1, pool_tokens, 1)
            dynamic_affinity = -((dyn_norm.unsqueeze(1) - dynamic_anchors) ** 2) / dynamic_sigma_sq

            token_coords = token_coords_by_width[cols]
            spatial_anchors = spatial_anchors_by_camera[cam_idx]
            spatial_distance = ((token_coords.unsqueeze(0) - spatial_anchors.unsqueeze(1)) ** 2).sum(dim=-1)
            spatial_affinity = -spatial_distance.unsqueeze(0) / spatial_sigma_sq

            logits = (
                soft_pool_dynamic_weight * dynamic_affinity
                + soft_pool_spatial_weight * spatial_affinity
            ) / soft_pool_temperature
            weights = torch.softmax(logits, dim=-1)
            keep_k.append(torch.bmm(weights, cam_k))
            keep_v.append(torch.bmm(weights, cam_v))
            col_start = col_end

    merged_k = torch.cat(keep_k, dim=1)
    merged_v = torch.cat(keep_v, dim=1)
    return merged_k, merged_v, {
        "mode": "dynamic_stratified_spatial_soft_pool",
        "original_seq_len": int(k.shape[1]),
        "merged_seq_len": int(merged_k.shape[1]),
        "object_tokens": object_token_count,
        "current_tokens": tokens_per_frame,
        "future_frames": num_frames - 1,
        "future_soft_pool_tokens_per_frame": future_pool_tokens_per_frame,
        "camera_quotas": 1,
        "soft_pool_temperature": soft_pool_temperature,
        "soft_pool_dynamic_weight": soft_pool_dynamic_weight,
        "soft_pool_spatial_weight": soft_pool_spatial_weight,
    }


def spatial_avg_pool_video_kv_for_action(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    camera_split_cols: tuple[int, ...],
    future_pool_hw_per_camera: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | str]]:
    """Use the existing camera-aware pool path with dynamic selection disabled."""
    camera_split_cols = tuple(int(x) for x in camera_split_cols)
    merged_k, merged_v, meta = merge_video_kv_for_action(
        k,
        v,
        object_token_count=object_token_count,
        num_frames=num_frames,
        grid_hw=grid_hw,
        future_topk_per_frame=0,
        future_pool_hw=(1, 1),
        camera_split_cols=camera_split_cols,
        future_topk_per_camera=tuple(0 for _ in camera_split_cols),
        future_pool_hw_per_camera=future_pool_hw_per_camera,
    )
    meta["mode"] = "camera_aware_future_spatial_avg_pool"
    return merged_k, merged_v, meta


def region_spatial_avg_pool_video_kv_for_action(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    future_pool_regions,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | str]]:
    """Average-pool future K/V over explicit 2D camera regions."""
    if k.shape != v.shape:
        raise ValueError(f"K/V shape mismatch: k={tuple(k.shape)} v={tuple(v.shape)}")
    if k.ndim != 3:
        raise ValueError(f"K/V must be [B,S,D], got {tuple(k.shape)}")

    object_token_count = int(object_token_count)
    num_frames = int(num_frames)
    grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
    if object_token_count < 0:
        raise ValueError(f"`object_token_count` must be non-negative, got {object_token_count}")
    if num_frames <= 0:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}")
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"`grid_hw` must be positive, got {grid_hw}")
    if not future_pool_regions:
        raise ValueError("`future_pool_regions` must contain at least one region")

    coverage = torch.zeros((grid_h, grid_w), dtype=torch.bool)
    regions = []
    for index, raw_region in enumerate(future_pool_regions):
        name = str(raw_region.get("name", f"region{index}"))
        row_start = int(raw_region["row_start"])
        row_end = int(raw_region["row_end"])
        col_start = int(raw_region["col_start"])
        col_end = int(raw_region["col_end"])
        pool_h, pool_w = (int(x) for x in raw_region["pool_hw"])
        if row_start < 0 or row_end > grid_h or row_start >= row_end:
            raise ValueError(
                f"Invalid future-pool rows for {name!r}: "
                f"[{row_start},{row_end}) with grid_h={grid_h}"
            )
        if col_start < 0 or col_end > grid_w or col_start >= col_end:
            raise ValueError(
                f"Invalid future-pool cols for {name!r}: "
                f"[{col_start},{col_end}) with grid_w={grid_w}"
            )
        region_h = row_end - row_start
        region_w = col_end - col_start
        if pool_h <= 0 or pool_w <= 0 or pool_h > region_h or pool_w > region_w:
            raise ValueError(
                f"Invalid future-pool output for {name!r}: pool={pool_h}x{pool_w}, "
                f"region={region_h}x{region_w}"
            )
        if coverage[row_start:row_end, col_start:col_end].any():
            raise ValueError(f"Future-pool region {name!r} overlaps an earlier region")
        coverage[row_start:row_end, col_start:col_end] = True
        regions.append(
            {
                "name": name,
                "row_start": row_start,
                "row_end": row_end,
                "col_start": col_start,
                "col_end": col_end,
                "pool_hw": (pool_h, pool_w),
            }
        )
    if not coverage.all():
        missing = int((~coverage).sum().item())
        raise ValueError(f"Future-pool regions must cover the full grid; missing {missing} tokens")

    tokens_per_frame = grid_h * grid_w
    expected_seq_len = object_token_count + num_frames * tokens_per_frame
    if k.shape[1] != expected_seq_len:
        raise ValueError(
            "Video K/V seq len mismatch for region average pool: "
            f"got {k.shape[1]}, expected {expected_seq_len} "
            f"(object={object_token_count}, frames={num_frames}, grid={grid_h}x{grid_w})"
        )

    prefix_current_end = object_token_count + tokens_per_frame
    keep_k = [k[:, :prefix_current_end]]
    keep_v = [v[:, :prefix_current_end]]
    video_k = k[:, object_token_count:].reshape(
        k.shape[0], num_frames, grid_h, grid_w, k.shape[-1]
    )
    video_v = v[:, object_token_count:].reshape(
        v.shape[0], num_frames, grid_h, grid_w, v.shape[-1]
    )
    future_tokens_per_frame = sum(
        int(region["pool_hw"][0]) * int(region["pool_hw"][1]) for region in regions
    )
    for frame_index in range(1, num_frames):
        for region in regions:
            row_slice = slice(region["row_start"], region["row_end"])
            col_slice = slice(region["col_start"], region["col_end"])
            output_hw = region["pool_hw"]
            for source, destination in ((video_k, keep_k), (video_v, keep_v)):
                region_tokens = source[:, frame_index, row_slice, col_slice]
                pooled = F.adaptive_avg_pool2d(
                    region_tokens.permute(0, 3, 1, 2), output_hw
                )
                destination.append(pooled.permute(0, 2, 3, 1).flatten(1, 2))

    merged_k = torch.cat(keep_k, dim=1)
    merged_v = torch.cat(keep_v, dim=1)
    return merged_k, merged_v, {
        "mode": "region_aware_future_spatial_avg_pool",
        "original_seq_len": int(k.shape[1]),
        "merged_seq_len": int(merged_k.shape[1]),
        "object_tokens": object_token_count,
        "current_frame_tokens": tokens_per_frame,
        "future_pool_tokens_per_frame": future_tokens_per_frame,
        "num_frames": num_frames,
        "num_regions": len(regions),
    }


def dynamic_block_refine_pool_video_kv_for_action(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    dynamic_refine_region,
    future_pool_regions,
    selection_mode: str = "trajectory_shared",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | str]]:
    """Refine high-motion blocks and average-pool the remaining regions.

    ``trajectory_shared`` selects one block set per sample/layer and reuses it
    for every future frame. ``framewise`` selects an independent block set for
    each future frame while keeping the output token count fixed.
    """
    if k.shape != v.shape:
        raise ValueError(f"K/V shape mismatch: k={tuple(k.shape)} v={tuple(v.shape)}")
    if k.ndim != 3:
        raise ValueError(f"K/V must be [B,S,D], got {tuple(k.shape)}")
    if not dynamic_refine_region:
        raise ValueError("`dynamic_refine_region` is required")
    if not future_pool_regions:
        raise ValueError("`future_pool_regions` must contain the fixed-pool regions")
    selection_mode = str(selection_mode)
    if selection_mode not in {"trajectory_shared", "framewise"}:
        raise ValueError(
            "`selection_mode` must be `trajectory_shared` or `framewise`, "
            f"got {selection_mode!r}"
        )

    object_token_count = int(object_token_count)
    num_frames = int(num_frames)
    grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
    if object_token_count < 0:
        raise ValueError(f"`object_token_count` must be non-negative, got {object_token_count}")
    if num_frames <= 0:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}")
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"`grid_hw` must be positive, got {grid_hw}")

    dynamic_name = str(dynamic_refine_region.get("name", "dynamic"))
    dynamic_row_start = int(dynamic_refine_region["row_start"])
    dynamic_row_end = int(dynamic_refine_region["row_end"])
    dynamic_col_start = int(dynamic_refine_region["col_start"])
    dynamic_col_end = int(dynamic_refine_region["col_end"])
    base_pool_h, base_pool_w = (int(x) for x in dynamic_refine_region["base_pool_hw"])
    topk_blocks = int(dynamic_refine_region["topk_blocks"])
    if (
        dynamic_row_start < 0
        or dynamic_row_end > grid_h
        or dynamic_row_start >= dynamic_row_end
        or dynamic_col_start < 0
        or dynamic_col_end > grid_w
        or dynamic_col_start >= dynamic_col_end
    ):
        raise ValueError(
            f"Invalid dynamic-refine region {dynamic_name!r}: "
            f"rows=[{dynamic_row_start},{dynamic_row_end}), "
            f"cols=[{dynamic_col_start},{dynamic_col_end}), grid={grid_h}x{grid_w}"
        )
    dynamic_h = dynamic_row_end - dynamic_row_start
    dynamic_w = dynamic_col_end - dynamic_col_start
    if base_pool_h <= 0 or base_pool_w <= 0:
        raise ValueError(
            f"`base_pool_hw` must be positive for {dynamic_name!r}, "
            f"got {base_pool_h}x{base_pool_w}"
        )
    if dynamic_h % base_pool_h != 0 or dynamic_w % base_pool_w != 0:
        raise ValueError(
            f"Dynamic-refine region {dynamic_name!r} must divide evenly into base blocks: "
            f"region={dynamic_h}x{dynamic_w}, base_pool={base_pool_h}x{base_pool_w}"
        )
    block_h = dynamic_h // base_pool_h
    block_w = dynamic_w // base_pool_w
    block_area = block_h * block_w
    num_base_blocks = base_pool_h * base_pool_w
    if topk_blocks <= 0 or topk_blocks > num_base_blocks:
        raise ValueError(
            f"`topk_blocks` must be in [1,{num_base_blocks}], got {topk_blocks}"
        )

    coverage = torch.zeros((grid_h, grid_w), dtype=torch.bool)
    coverage[
        dynamic_row_start:dynamic_row_end,
        dynamic_col_start:dynamic_col_end,
    ] = True
    fixed_regions = []
    for index, raw_region in enumerate(future_pool_regions):
        name = str(raw_region.get("name", f"region{index}"))
        row_start = int(raw_region["row_start"])
        row_end = int(raw_region["row_end"])
        col_start = int(raw_region["col_start"])
        col_end = int(raw_region["col_end"])
        pool_h, pool_w = (int(x) for x in raw_region["pool_hw"])
        if (
            row_start < 0
            or row_end > grid_h
            or row_start >= row_end
            or col_start < 0
            or col_end > grid_w
            or col_start >= col_end
        ):
            raise ValueError(
                f"Invalid fixed-pool region {name!r}: rows=[{row_start},{row_end}), "
                f"cols=[{col_start},{col_end}), grid={grid_h}x{grid_w}"
            )
        region_h = row_end - row_start
        region_w = col_end - col_start
        if pool_h <= 0 or pool_w <= 0 or pool_h > region_h or pool_w > region_w:
            raise ValueError(
                f"Invalid fixed-pool output for {name!r}: pool={pool_h}x{pool_w}, "
                f"region={region_h}x{region_w}"
            )
        if coverage[row_start:row_end, col_start:col_end].any():
            raise ValueError(f"Fixed-pool region {name!r} overlaps another region")
        coverage[row_start:row_end, col_start:col_end] = True
        fixed_regions.append(
            {
                "name": name,
                "row_start": row_start,
                "row_end": row_end,
                "col_start": col_start,
                "col_end": col_end,
                "pool_hw": (pool_h, pool_w),
            }
        )
    if not coverage.all():
        missing = int((~coverage).sum().item())
        raise ValueError(f"Dynamic and fixed-pool regions must cover the full grid; missing {missing} tokens")

    tokens_per_frame = grid_h * grid_w
    expected_seq_len = object_token_count + num_frames * tokens_per_frame
    if k.shape[1] != expected_seq_len:
        raise ValueError(
            "Video K/V seq len mismatch for dynamic block refine pool: "
            f"got {k.shape[1]}, expected {expected_seq_len} "
            f"(object={object_token_count}, frames={num_frames}, grid={grid_h}x{grid_w})"
        )

    batch_size, _, dim = k.shape
    prefix_current_end = object_token_count + tokens_per_frame
    keep_k = [k[:, :prefix_current_end]]
    keep_v = [v[:, :prefix_current_end]]
    video_k = k[:, object_token_count:].reshape(
        batch_size, num_frames, grid_h, grid_w, dim
    )
    video_v = v[:, object_token_count:].reshape(
        batch_size, num_frames, grid_h, grid_w, dim
    )
    dynamic_tokens_per_frame = num_base_blocks + topk_blocks * (block_area - 1)
    fixed_tokens_per_frame = sum(
        int(region["pool_hw"][0]) * int(region["pool_hw"][1])
        for region in fixed_regions
    )
    future_tokens_per_frame = dynamic_tokens_per_frame + fixed_tokens_per_frame
    if num_frames == 1:
        return keep_k[0], keep_v[0], {
            "mode": (
                "framewise_dynamic_block_refine_pool"
                if selection_mode == "framewise"
                else "region_aware_dynamic_block_refine_pool"
            ),
            "original_seq_len": int(k.shape[1]),
            "merged_seq_len": int(k.shape[1]),
            "object_tokens": object_token_count,
            "current_frame_tokens": tokens_per_frame,
            "future_pool_tokens_per_frame": 0,
            "dynamic_base_blocks": num_base_blocks,
            "dynamic_refined_blocks": topk_blocks,
            "dynamic_tokens_per_frame": dynamic_tokens_per_frame,
            "fixed_pool_regions": len(fixed_regions),
            "num_frames": num_frames,
        }

    dynamic_v = video_v[
        :,
        :,
        dynamic_row_start:dynamic_row_end,
        dynamic_col_start:dynamic_col_end,
    ]
    current_v = dynamic_v[:, :1]
    # Keep the future-frame axis for framewise selection. The channel score is
    # mean(abs(V_future - V_current)), not abs(mean(V_future - V_current)).
    motion_hw = (dynamic_v[:, 1:] - current_v).abs().mean(dim=4)
    motion_blocks = (
        motion_hw.reshape(
            batch_size, num_frames - 1, base_pool_h, block_h, base_pool_w, block_w
        )
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(batch_size, num_frames - 1, num_base_blocks, block_area)
    )
    block_scores = motion_blocks.mean(dim=-1)
    if selection_mode == "framewise":
        selected_blocks = torch.topk(
            block_scores.detach(), topk_blocks, dim=2, largest=True, sorted=False
        ).indices
        selected_blocks = selected_blocks.sort(dim=2).values
        selected_mask = torch.zeros(
            (batch_size, num_frames - 1, num_base_blocks),
            dtype=torch.bool,
            device=k.device,
        )
        selected_mask.scatter_(2, selected_blocks, True)
        all_block_indices = torch.arange(num_base_blocks, device=k.device).expand(
            batch_size, num_frames - 1, -1
        )
        unselected_blocks = all_block_indices.masked_select(~selected_mask).reshape(
            batch_size, num_frames - 1, num_base_blocks - topk_blocks
        )
    else:
        selected_blocks = torch.topk(
            block_scores.detach().mean(dim=1), topk_blocks, dim=1, largest=True, sorted=False
        ).indices
        selected_blocks = selected_blocks.sort(dim=1).values
        selected_mask = torch.zeros(
            (batch_size, num_base_blocks), dtype=torch.bool, device=k.device
        )
        selected_mask.scatter_(1, selected_blocks, True)
        all_block_indices = torch.arange(num_base_blocks, device=k.device).expand(batch_size, -1)
        unselected_blocks = all_block_indices.masked_select(~selected_mask).reshape(
            batch_size, num_base_blocks - topk_blocks
        )

    def split_blocks(frame_region: torch.Tensor) -> torch.Tensor:
        return (
            frame_region.reshape(
                batch_size,
                base_pool_h,
                block_h,
                base_pool_w,
                block_w,
                dim,
            )
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch_size, num_base_blocks, block_area, dim)
        )

    for frame_index in range(1, num_frames):
        selection_index = frame_index - 1
        if selection_mode == "framewise":
            frame_selected_blocks = selected_blocks[:, selection_index]
            frame_unselected_blocks = unselected_blocks[:, selection_index]
        else:
            frame_selected_blocks = selected_blocks
            frame_unselected_blocks = unselected_blocks
        for source, destination in ((video_k, keep_k), (video_v, keep_v)):
            frame_region = source[
                :,
                frame_index,
                dynamic_row_start:dynamic_row_end,
                dynamic_col_start:dynamic_col_end,
            ]
            blocks = split_blocks(frame_region)
            coarse = blocks.mean(dim=2)
            coarse_indices = frame_unselected_blocks.unsqueeze(-1).expand(-1, -1, dim)
            unselected_coarse = torch.gather(coarse, 1, coarse_indices)
            fine_indices = frame_selected_blocks[:, :, None, None].expand(
                -1, -1, block_area, dim
            )
            selected_fine = torch.gather(blocks, 1, fine_indices).flatten(1, 2)
            destination.append(torch.cat((unselected_coarse, selected_fine), dim=1))

        for region in fixed_regions:
            row_slice = slice(region["row_start"], region["row_end"])
            col_slice = slice(region["col_start"], region["col_end"])
            output_hw = region["pool_hw"]
            for source, destination in ((video_k, keep_k), (video_v, keep_v)):
                region_tokens = source[:, frame_index, row_slice, col_slice]
                pooled = F.adaptive_avg_pool2d(
                    region_tokens.permute(0, 3, 1, 2), output_hw
                )
                destination.append(pooled.permute(0, 2, 3, 1).flatten(1, 2))

    merged_k = torch.cat(keep_k, dim=1)
    merged_v = torch.cat(keep_v, dim=1)
    return merged_k, merged_v, {
        "mode": (
            "framewise_dynamic_block_refine_pool"
            if selection_mode == "framewise"
            else "region_aware_dynamic_block_refine_pool"
        ),
        "original_seq_len": int(k.shape[1]),
        "merged_seq_len": int(merged_k.shape[1]),
        "object_tokens": object_token_count,
        "current_frame_tokens": tokens_per_frame,
        "future_pool_tokens_per_frame": future_tokens_per_frame,
        "dynamic_base_blocks": num_base_blocks,
        "dynamic_refined_blocks": topk_blocks,
        "dynamic_tokens_per_frame": dynamic_tokens_per_frame,
        "fixed_pool_regions": len(fixed_regions),
        "num_frames": num_frames,
    }


def dynamic_block_refine_pool_video_kv_layers_for_action(
    k_layers: torch.Tensor,
    v_layers: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    dynamic_refine_region,
    future_pool_regions,
    selection_mode: str = "trajectory_shared",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | str]]:
    """Apply dynamic K/V pooling independently to every layer in one batched call.

    The layer dimension is folded into batch before delegating to the canonical
    single-layer implementation. This preserves each layer's own V-based block
    selection while avoiding per-layer Python dispatch and small pooling calls.
    """
    if k_layers.shape != v_layers.shape:
        raise ValueError(f"Layer K/V shape mismatch: k={tuple(k_layers.shape)} v={tuple(v_layers.shape)}")
    if k_layers.ndim != 4:
        raise ValueError(f"Layer K/V must be [L,B,S,D], got {tuple(k_layers.shape)}")

    num_layers, batch_size, seq_len, dim = k_layers.shape
    if num_layers <= 0 or batch_size <= 0:
        raise ValueError(f"Layer K/V requires positive L and B, got L={num_layers}, B={batch_size}")
    flat_k = k_layers.reshape(num_layers * batch_size, seq_len, dim)
    flat_v = v_layers.reshape(num_layers * batch_size, seq_len, dim)
    merged_k, merged_v, merge_meta = dynamic_block_refine_pool_video_kv_for_action(
        flat_k,
        flat_v,
        object_token_count=object_token_count,
        num_frames=num_frames,
        grid_hw=grid_hw,
        dynamic_refine_region=dynamic_refine_region,
        future_pool_regions=future_pool_regions,
        selection_mode=selection_mode,
    )
    merged_seq_len = int(merged_k.shape[1])
    return (
        merged_k.reshape(num_layers, batch_size, merged_seq_len, dim),
        merged_v.reshape(num_layers, batch_size, merged_seq_len, dim),
        merge_meta,
    )


def merge_video_kv_for_action(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    object_token_count: int,
    num_frames: int,
    grid_hw: tuple[int, int],
    future_topk_per_frame: int,
    future_pool_hw: tuple[int, int],
    camera_split_cols: tuple[int, ...] | None = None,
    future_topk_per_camera: tuple[int, ...] | None = None,
    future_pool_hw_per_camera: tuple[tuple[int, int], ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Compress action-readable video K/V while preserving object/current tokens.

    Layout contract is `[object prefix] + [frame0 patches] + [future frame patches]`.
    Object prefix and frame0 patches are kept exactly. For every future frame,
    dynamic tokens are selected by `mean_abs(V_future - V_current_same_spatial)`;
    the spatial field is summarized by adaptive average pooling.
    The same selected/pool layout is applied to K and V.
    """
    if k.shape != v.shape:
        raise ValueError(f"K/V shape mismatch: k={tuple(k.shape)} v={tuple(v.shape)}")
    if k.ndim != 3:
        raise ValueError(f"K/V must be [B,S,D], got {tuple(k.shape)}")
    object_token_count = int(object_token_count)
    num_frames = int(num_frames)
    grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
    pool_h, pool_w = (int(future_pool_hw[0]), int(future_pool_hw[1]))
    future_topk_per_frame = int(future_topk_per_frame)
    if object_token_count < 0:
        raise ValueError(f"`object_token_count` must be non-negative, got {object_token_count}")
    if num_frames <= 0:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}")
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"`grid_hw` must be positive, got {grid_hw}")
    if pool_h <= 0 or pool_w <= 0:
        raise ValueError(f"`future_pool_hw` must be positive, got {future_pool_hw}")
    tokens_per_frame = grid_h * grid_w
    expected_seq_len = object_token_count + num_frames * tokens_per_frame
    if k.shape[1] != expected_seq_len:
        raise ValueError(
            "Video K/V seq len mismatch for merge: "
            f"got {k.shape[1]}, expected {expected_seq_len} "
            f"(object={object_token_count}, frames={num_frames}, grid={grid_h}x{grid_w})."
        )
    if future_topk_per_frame < 0:
        raise ValueError(f"`future_topk_per_frame` must be non-negative, got {future_topk_per_frame}")
    if future_topk_per_frame > tokens_per_frame:
        raise ValueError(
            "`future_topk_per_frame` cannot exceed tokens_per_frame, "
            f"got {future_topk_per_frame} and {tokens_per_frame}."
        )
    use_camera_quotas = future_topk_per_camera is not None
    if use_camera_quotas:
        if camera_split_cols is None:
            raise ValueError("`camera_split_cols` is required when `future_topk_per_camera` is set.")
        camera_split_cols = tuple(int(x) for x in camera_split_cols)
        future_topk_per_camera = tuple(int(x) for x in future_topk_per_camera)
        if future_pool_hw_per_camera is None:
            future_pool_hw_per_camera = tuple((pool_h, pool_w) for _ in camera_split_cols)
        else:
            future_pool_hw_per_camera = tuple((int(hw[0]), int(hw[1])) for hw in future_pool_hw_per_camera)
        if len(camera_split_cols) != len(future_topk_per_camera):
            raise ValueError(
                "`camera_split_cols` and `future_topk_per_camera` length mismatch: "
                f"{len(camera_split_cols)} vs {len(future_topk_per_camera)}."
            )
        if len(camera_split_cols) != len(future_pool_hw_per_camera):
            raise ValueError(
                "`camera_split_cols` and `future_pool_hw_per_camera` length mismatch: "
                f"{len(camera_split_cols)} vs {len(future_pool_hw_per_camera)}."
            )
        if sum(camera_split_cols) != grid_w:
            raise ValueError(f"`camera_split_cols` must sum to grid_w={grid_w}, got {camera_split_cols}.")
        for cam_idx, (cols, topk_cam, pool_hw_cam) in enumerate(
            zip(camera_split_cols, future_topk_per_camera, future_pool_hw_per_camera)
        ):
            if cols <= 0:
                raise ValueError(f"`camera_split_cols[{cam_idx}]` must be positive, got {cols}.")
            max_cam_tokens = grid_h * cols
            if topk_cam < 0 or topk_cam > max_cam_tokens:
                raise ValueError(
                    f"`future_topk_per_camera[{cam_idx}]` must be in [0,{max_cam_tokens}], got {topk_cam}."
                )
            if pool_hw_cam[0] <= 0 or pool_hw_cam[1] <= 0:
                raise ValueError(
                    f"`future_pool_hw_per_camera[{cam_idx}]` must be positive, got {pool_hw_cam}."
                )

    keep_k = [k[:, : object_token_count + tokens_per_frame]]
    keep_v = [v[:, : object_token_count + tokens_per_frame]]
    if num_frames == 1:
        merged_k = torch.cat(keep_k, dim=1)
        merged_v = torch.cat(keep_v, dim=1)
        return merged_k, merged_v, {
            "original_seq_len": int(k.shape[1]),
            "merged_seq_len": int(merged_k.shape[1]),
            "object_tokens": object_token_count,
            "current_tokens": tokens_per_frame,
            "future_frames": 0,
            "future_topk_per_frame": 0,
            "future_pool_tokens_per_frame": 0,
        }

    video_v = v[:, object_token_count:].reshape(k.shape[0], num_frames, tokens_per_frame, k.shape[2])
    current_v = video_v[:, 0]
    if use_camera_quotas:
        pool_tokens_per_frame = sum(int(hw[0]) * int(hw[1]) for hw in future_pool_hw_per_camera)
    else:
        pool_tokens_per_frame = pool_h * pool_w
    for frame_idx in range(1, num_frames):
        start = object_token_count + frame_idx * tokens_per_frame
        end = start + tokens_per_frame
        frame_k = k[:, start:end]
        frame_v = v[:, start:end]
        if use_camera_quotas:
            score_hw = None
            if any(topk_cam > 0 for topk_cam in future_topk_per_camera):
                score_hw = (video_v[:, frame_idx] - current_v).abs().mean(dim=-1).reshape(
                    k.shape[0], grid_h, grid_w
                )
            frame_k_hw = frame_k.reshape(k.shape[0], grid_h, grid_w, k.shape[2])
            frame_v_hw = frame_v.reshape(k.shape[0], grid_h, grid_w, k.shape[2])
            col_start = 0
            for cols, topk_cam, pool_hw_cam in zip(
                camera_split_cols,
                future_topk_per_camera,
                future_pool_hw_per_camera,
            ):
                col_end = col_start + cols
                cam_tokens = grid_h * cols
                cam_k = frame_k_hw[:, :, col_start:col_end].reshape(k.shape[0], cam_tokens, k.shape[2])
                cam_v = frame_v_hw[:, :, col_start:col_end].reshape(k.shape[0], cam_tokens, k.shape[2])
                if topk_cam > 0:
                    assert score_hw is not None
                    cam_score = score_hw[:, :, col_start:col_end].reshape(k.shape[0], cam_tokens)
                    local_idx = torch.topk(cam_score, k=topk_cam, dim=1, sorted=True).indices
                    gather_idx = local_idx.unsqueeze(-1).expand(-1, -1, k.shape[2])
                    keep_k.append(torch.gather(cam_k, dim=1, index=gather_idx))
                    keep_v.append(torch.gather(cam_v, dim=1, index=gather_idx))
                pooled_k = torch.nn.functional.adaptive_avg_pool2d(
                    frame_k_hw[:, :, col_start:col_end].permute(0, 3, 1, 2),
                    output_size=pool_hw_cam,
                ).permute(0, 2, 3, 1).reshape(k.shape[0], pool_hw_cam[0] * pool_hw_cam[1], k.shape[2])
                pooled_v = torch.nn.functional.adaptive_avg_pool2d(
                    frame_v_hw[:, :, col_start:col_end].permute(0, 3, 1, 2),
                    output_size=pool_hw_cam,
                ).permute(0, 2, 3, 1).reshape(k.shape[0], pool_hw_cam[0] * pool_hw_cam[1], k.shape[2])
                keep_k.append(pooled_k)
                keep_v.append(pooled_v)
                col_start = col_end
            continue

        if future_topk_per_frame > 0:
            score = (video_v[:, frame_idx] - current_v).abs().mean(dim=-1)
            topk_idx = torch.topk(score, k=future_topk_per_frame, dim=1, sorted=True).indices
            gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, k.shape[2])
            keep_k.append(torch.gather(frame_k, dim=1, index=gather_idx))
            keep_v.append(torch.gather(frame_v, dim=1, index=gather_idx))
        pooled_k = torch.nn.functional.adaptive_avg_pool2d(
            frame_k.reshape(k.shape[0], grid_h, grid_w, k.shape[2]).permute(0, 3, 1, 2),
            output_size=(pool_h, pool_w),
        ).permute(0, 2, 3, 1).reshape(k.shape[0], pool_tokens_per_frame, k.shape[2])
        pooled_v = torch.nn.functional.adaptive_avg_pool2d(
            frame_v.reshape(k.shape[0], grid_h, grid_w, k.shape[2]).permute(0, 3, 1, 2),
            output_size=(pool_h, pool_w),
        ).permute(0, 2, 3, 1).reshape(k.shape[0], pool_tokens_per_frame, k.shape[2])
        keep_k.append(pooled_k)
        keep_v.append(pooled_v)

    merged_k = torch.cat(keep_k, dim=1)
    merged_v = torch.cat(keep_v, dim=1)
    return merged_k, merged_v, {
        "original_seq_len": int(k.shape[1]),
        "merged_seq_len": int(merged_k.shape[1]),
        "object_tokens": object_token_count,
        "current_tokens": tokens_per_frame,
        "future_frames": num_frames - 1,
        "future_topk_per_frame": (
            int(sum(future_topk_per_camera)) if use_camera_quotas else future_topk_per_frame
        ),
        "future_pool_tokens_per_frame": pool_tokens_per_frame,
        "camera_quotas": int(use_camera_quotas),
    }


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
        kv_merge_config: Optional[dict] = None,
        collect_object_readouts: bool = False,
        return_video_tokens: bool = False,
    ) -> list[dict[str, torch.Tensor]] | dict[str, object]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].
            kv_merge_config: Optional action-readable K/V merge config. When set
                with `enabled=true`, cached K/V tensors are compressed but video
                prefill still updates full video tokens.
            collect_object_readouts: If true, also return full-video object
                readouts collected from the video branch. Default false preserves
                the legacy list return type.
            return_video_tokens: If true, return a dict containing final full
                video tokens in addition to the cache, without requiring object
                readout collection.

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        merge_enabled = bool(kv_merge_config and kv_merge_config.get("enabled", False))
        merge_meta: dict[str, int | float] | None = None
        if merge_enabled:
            merge_mode = str(kv_merge_config.get("mode", "camera_aware_dynamic_topk_pool"))
            grid_hw = tuple(int(x) for x in kv_merge_config["grid_hw"])
            num_frames = int(kv_merge_config["num_frames"])
            object_token_count = int(kv_merge_config.get("object_token_count", 0))
            future_topk_per_frame = int(kv_merge_config.get("future_topk_per_frame", 24))
            future_pool_hw = tuple(int(x) for x in kv_merge_config.get("future_pool_hw", (2, 4)))
            camera_split_cols = kv_merge_config.get("camera_split_cols", None)
            if camera_split_cols is not None:
                camera_split_cols = tuple(int(x) for x in camera_split_cols)
            future_topk_per_camera = kv_merge_config.get("future_topk_per_camera", None)
            if future_topk_per_camera is not None:
                future_topk_per_camera = tuple(int(x) for x in future_topk_per_camera)
            future_pool_hw_per_camera = kv_merge_config.get("future_pool_hw_per_camera", None)
            if future_pool_hw_per_camera is not None:
                future_pool_hw_per_camera = tuple(tuple(int(v) for v in hw) for hw in future_pool_hw_per_camera)
            soft_pool_tokens_per_camera = tuple(
                int(x) for x in kv_merge_config.get("soft_pool_tokens_per_camera", (20, 12))
            )
            soft_pool_temperature = float(kv_merge_config.get("soft_pool_temperature", 1.0))
            soft_pool_dynamic_weight = float(kv_merge_config.get("soft_pool_dynamic_weight", 1.0))
            soft_pool_spatial_weight = float(kv_merge_config.get("soft_pool_spatial_weight", 1.0))
            soft_pool_dynamic_sigma = float(kv_merge_config.get("soft_pool_dynamic_sigma", 0.20))
            soft_pool_spatial_sigma = float(kv_merge_config.get("soft_pool_spatial_sigma", 0.35))
            soft_pool_left_dynamic_anchors = kv_merge_config.get("soft_pool_left_dynamic_anchors", None)
            if soft_pool_left_dynamic_anchors is not None:
                soft_pool_left_dynamic_anchors = tuple(float(x) for x in soft_pool_left_dynamic_anchors)
            soft_pool_right_dynamic_anchors = kv_merge_config.get("soft_pool_right_dynamic_anchors", None)
            if soft_pool_right_dynamic_anchors is not None:
                soft_pool_right_dynamic_anchors = tuple(float(x) for x in soft_pool_right_dynamic_anchors)
            soft_pool_regions = kv_merge_config.get("soft_pool_regions", None)
            dynamic_refine_region = kv_merge_config.get("dynamic_refine_region", None)
            future_pool_regions = kv_merge_config.get("future_pool_regions", None)

        dynamic_block_modes = {
            "region_aware_dynamic_block_refine_pool": "trajectory_shared",
            "framewise_dynamic_block_refine_pool": "framewise",
        }
        defer_dynamic_block_merge = merge_enabled and merge_mode in dynamic_block_modes

        expert = self.mixtures["video"]
        readout_layers = set()
        object_readouts: dict[str, list[torch.Tensor | int]] = {
            "layers": [],
            "bbox_cxcywh_norm": [],
            "dino_tokens": [],
        }
        if collect_object_readouts:
            if not bool(getattr(expert, "object_aware", False)):
                raise ValueError("Object readout collection requires `video.object_aware=true`.")
            readout_layers = set(int(i) for i in getattr(expert, "object_readout_layers", ()))
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            cache_k = k
            cache_v = v
            if merge_enabled and not defer_dynamic_block_merge:
                if merge_mode == "camera_aware_dynamic_topk_pool":
                    cache_k, cache_v, merge_meta = merge_video_kv_for_action(
                        k,
                        v,
                        object_token_count=object_token_count,
                        num_frames=num_frames,
                        grid_hw=grid_hw,
                        future_topk_per_frame=future_topk_per_frame,
                        future_pool_hw=future_pool_hw,
                        camera_split_cols=camera_split_cols,
                        future_topk_per_camera=future_topk_per_camera,
                        future_pool_hw_per_camera=future_pool_hw_per_camera,
                    )
                elif merge_mode == "dynamic_stratified_spatial_soft_pool":
                    cache_k, cache_v, merge_meta = soft_pool_video_kv_for_action(
                        k,
                        v,
                        object_token_count=object_token_count,
                        num_frames=num_frames,
                        grid_hw=grid_hw,
                        camera_split_cols=camera_split_cols,
                        soft_pool_tokens_per_camera=soft_pool_tokens_per_camera,
                        soft_pool_temperature=soft_pool_temperature,
                        soft_pool_dynamic_weight=soft_pool_dynamic_weight,
                        soft_pool_spatial_weight=soft_pool_spatial_weight,
                        soft_pool_dynamic_sigma=soft_pool_dynamic_sigma,
                        soft_pool_spatial_sigma=soft_pool_spatial_sigma,
                        soft_pool_left_dynamic_anchors=soft_pool_left_dynamic_anchors,
                        soft_pool_right_dynamic_anchors=soft_pool_right_dynamic_anchors,
                        soft_pool_regions=soft_pool_regions,
                    )
                elif merge_mode == "camera_aware_future_spatial_avg_pool":
                    if camera_split_cols is None or future_pool_hw_per_camera is None:
                        raise ValueError(
                            "`camera_split_cols` and `future_pool_hw_per_camera` are required for "
                            "`camera_aware_future_spatial_avg_pool`."
                        )
                    cache_k, cache_v, merge_meta = spatial_avg_pool_video_kv_for_action(
                        k,
                        v,
                        object_token_count=object_token_count,
                        num_frames=num_frames,
                        grid_hw=grid_hw,
                        camera_split_cols=camera_split_cols,
                        future_pool_hw_per_camera=future_pool_hw_per_camera,
                    )
                elif merge_mode == "region_aware_future_spatial_avg_pool":
                    cache_k, cache_v, merge_meta = region_spatial_avg_pool_video_kv_for_action(
                        k,
                        v,
                        object_token_count=object_token_count,
                        num_frames=num_frames,
                        grid_hw=grid_hw,
                        future_pool_regions=future_pool_regions,
                    )
                else:
                    raise ValueError(f"Unsupported MoT video K/V merge mode: {merge_mode!r}.")
            layer_cache = {"k": cache_k, "v": cache_v}
            if merge_meta is not None:
                layer_cache["merge_meta"] = merge_meta
            kv_cache.append(layer_cache)

            if collect_object_readouts and layer_idx in readout_layers:
                readout = expert.readout_object_tokens(x, layer_idx=layer_idx)
                object_readouts["layers"].append(int(layer_idx))
                if "bbox_cxcywh_norm" in readout:
                    object_readouts["bbox_cxcywh_norm"].append(readout["bbox_cxcywh_norm"])
                object_readouts["dino_tokens"].append(readout["dino_tokens"])

        if defer_dynamic_block_merge:
            raw_k = torch.stack([layer_cache["k"] for layer_cache in kv_cache], dim=0)
            raw_v = torch.stack([layer_cache["v"] for layer_cache in kv_cache], dim=0)
            merged_k, merged_v, merge_meta = dynamic_block_refine_pool_video_kv_layers_for_action(
                raw_k,
                raw_v,
                object_token_count=object_token_count,
                num_frames=num_frames,
                grid_hw=grid_hw,
                dynamic_refine_region=dynamic_refine_region,
                future_pool_regions=future_pool_regions,
                selection_mode=dynamic_block_modes[merge_mode],
            )
            kv_cache = [
                {"k": merged_k[layer_idx], "v": merged_v[layer_idx], "merge_meta": dict(merge_meta)}
                for layer_idx in range(self.num_layers)
            ]
        if not collect_object_readouts and not return_video_tokens:
            return kv_cache

        output: dict[str, object] = {"kv_cache": kv_cache}
        if return_video_tokens or collect_object_readouts:
            output["video_tokens"] = x
        if not collect_object_readouts:
            return output

        if object_readouts["dino_tokens"]:
            dino_readouts = torch.stack(object_readouts["dino_tokens"], dim=1)
            layers = tuple(object_readouts["layers"])
            if hasattr(expert, "finalize_object_outputs"):
                output["object_readouts"] = expert.finalize_object_outputs(
                    x,
                    dino_readouts=dino_readouts,
                    layers=layers,
                )
            else:
                output["object_readouts"] = {
                    "layers": layers,
                    "dino_tokens": dino_readouts,
                }
            if object_readouts["bbox_cxcywh_norm"]:
                output["object_readouts"]["bbox_cxcywh_norm"] = torch.stack(
                    object_readouts["bbox_cxcywh_norm"],
                    dim=1,
                )
        else:
            batch_size = int(video_tokens.shape[0])
            device = video_tokens.device
            dtype = video_tokens.dtype
            version = str(getattr(expert, "object_aware_version", "v1_frame0_cache"))
            empty = {
                "version": version,
                "layers": tuple(),
                "dino_tokens": torch.empty(
                    (
                        batch_size,
                        0,
                        int(getattr(expert, "object_dino_tokens", 0)),
                        int(getattr(expert, "object_dino_dim", 0)),
                    ),
                    device=device,
                    dtype=dtype,
                ),
            }
            if version != "v2_densebbox":
                empty["bbox_cxcywh_norm"] = torch.empty((batch_size, 0, 4), device=device, dtype=dtype)
            else:
                empty["object_bbox_traj"] = torch.empty((batch_size, 0, 4), device=device, dtype=dtype)
                empty["gripper_bbox_traj"] = torch.empty((batch_size, 0, 4), device=device, dtype=dtype)
            output["object_readouts"] = empty
        return output

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        collect_object_readouts: bool = False,
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        object_readouts: dict[str, list[torch.Tensor | int]] = {
            "layers": [],
            "bbox_cxcywh_norm": [],
            "dino_tokens": [],
        }
        video_expert = self.mixtures["video"] if "video" in self.mixtures else None
        readout_layers = set()
        if collect_object_readouts:
            if video_expert is None:
                raise ValueError("Object readout collection requires a `video` expert.")
            if not bool(getattr(video_expert, "object_aware", False)):
                raise ValueError("Object readout collection requires `video.object_aware=true`.")
            readout_layers = set(int(i) for i in getattr(video_expert, "object_readout_layers", ()))

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

            if collect_object_readouts and layer_idx in readout_layers:
                readout = video_expert.readout_object_tokens(
                    tokens_all["video"],
                    layer_idx=layer_idx,
                )
                object_readouts["layers"].append(int(layer_idx))
                if "bbox_cxcywh_norm" in readout:
                    object_readouts["bbox_cxcywh_norm"].append(readout["bbox_cxcywh_norm"])
                object_readouts["dino_tokens"].append(readout["dino_tokens"])

        if collect_object_readouts:
            tokens_all = dict(tokens_all)
            if object_readouts["dino_tokens"]:
                dino_readouts = torch.stack(object_readouts["dino_tokens"], dim=1)
                layers = tuple(object_readouts["layers"])
                if hasattr(video_expert, "finalize_object_outputs"):
                    tokens_all["object_readouts"] = video_expert.finalize_object_outputs(
                        tokens_all["video"],
                        dino_readouts=dino_readouts,
                        layers=layers,
                    )
                else:
                    tokens_all["object_readouts"] = {
                        "layers": layers,
                        "dino_tokens": dino_readouts,
                    }
                if object_readouts["bbox_cxcywh_norm"]:
                    tokens_all["object_readouts"]["bbox_cxcywh_norm"] = torch.stack(
                        object_readouts["bbox_cxcywh_norm"],
                        dim=1,
                    )
            else:
                batch_size = next(iter(tokens_all.values())).shape[0]
                device = next(iter(tokens_all.values())).device
                dtype = next(iter(tokens_all.values())).dtype
                version = str(getattr(video_expert, "object_aware_version", "v1_frame0_cache"))
                tokens_all["object_readouts"] = {
                    "version": version,
                    "layers": tuple(),
                    "dino_tokens": torch.empty(
                        (
                            batch_size,
                            0,
                            int(getattr(video_expert, "object_dino_tokens", 0)),
                            int(getattr(video_expert, "object_dino_dim", 0)),
                        ),
                        device=device,
                        dtype=dtype,
                    ),
                }
                if version != "v2_densebbox":
                    tokens_all["object_readouts"]["bbox_cxcywh_norm"] = torch.empty(
                        (batch_size, 0, 4),
                        device=device,
                        dtype=dtype,
                    )
                else:
                    tokens_all["object_readouts"]["object_bbox_traj"] = torch.empty(
                        (batch_size, 0, 4),
                        device=device,
                        dtype=dtype,
                    )
                    tokens_all["object_readouts"]["gripper_bbox_traj"] = torch.empty(
                        (batch_size, 0, 4),
                        device=device,
                        dtype=dtype,
                    )

        return tokens_all
