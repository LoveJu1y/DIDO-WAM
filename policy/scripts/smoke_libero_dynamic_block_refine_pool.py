#!/usr/bin/env python3
"""Smoke-test LIBERO main-camera block refinement and wrist pooling."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from dido.models.wan22.mot import MoT
from dido.models.wan22.mot import dynamic_block_refine_pool_video_kv_for_action
from dido.models.wan22.wan_video_dit import WanVideoDiT


DYNAMIC_REGION = {
    "name": "main_core",
    "row_start": 1,
    "row_end": 7,
    "col_start": 1,
    "col_end": 7,
    "base_pool_hw": (3, 3),
    "topk_blocks": 3,
}
FIXED_REGIONS = (
    {
        "name": "main_top",
        "row_start": 0,
        "row_end": 1,
        "col_start": 0,
        "col_end": 7,
        "pool_hw": (1, 1),
    },
    {
        "name": "main_left",
        "row_start": 1,
        "row_end": 7,
        "col_start": 0,
        "col_end": 1,
        "pool_hw": (1, 1),
    },
    {
        "name": "wrist",
        "row_start": 0,
        "row_end": 7,
        "col_start": 7,
        "col_end": 14,
        "pool_hw": (3, 4),
    },
)


def _main_blocks(frame: torch.Tensor) -> torch.Tensor:
    core = frame[:, 1:7, 1:7]
    batch, _, _, dim = core.shape
    return (
        core.reshape(batch, 3, 2, 3, 2, dim)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, 9, 4, dim)
    )


def _expected_dynamic(frame: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    blocks = _main_blocks(frame)
    outputs = []
    for batch_index in range(frame.shape[0]):
        sample_selected = selected[batch_index].sort().values
        mask = torch.zeros(9, dtype=torch.bool)
        mask[sample_selected] = True
        coarse = blocks[batch_index : batch_index + 1, ~mask].mean(dim=2)
        fine = blocks[batch_index : batch_index + 1, sample_selected].flatten(1, 2)
        outputs.append(torch.cat((coarse, fine), dim=1))
    return torch.cat(outputs, dim=0)


def _expected_fixed(frame: torch.Tensor, region: dict) -> torch.Tensor:
    crop = frame[
        :,
        region["row_start"] : region["row_end"],
        region["col_start"] : region["col_end"],
    ]
    pooled = F.adaptive_avg_pool2d(crop.permute(0, 3, 1, 2), region["pool_hw"])
    return pooled.permute(0, 2, 3, 1).flatten(1, 2)


def _set_block_motion(
    video_v: torch.Tensor,
    *,
    batch_index: int,
    block_index: int,
    frame_indices: range,
    value: float,
) -> None:
    block_row, block_col = divmod(block_index, 3)
    rows = slice(1 + block_row * 2, 1 + block_row * 2 + 2)
    cols = slice(1 + block_col * 2, 1 + block_col * 2 + 2)
    video_v[batch_index, frame_indices, rows, cols] = value


def _make_tiny_dit(*, object_aware: bool) -> WanVideoDiT:
    return WanVideoDiT(
        hidden_dim=32,
        in_dim=4,
        ffn_dim=64,
        out_dim=4,
        text_dim=16,
        freq_dim=8,
        eps=1.0e-6,
        patch_size=(1, 1, 1),
        num_heads=4,
        attn_head_dim=8,
        num_layers=2,
        has_image_input=False,
        seperated_timestep=True,
        object_aware=object_aware,
        object_aware_version="v2_densebbox",
        object_readout_layers=(0, 1),
        object_dino_tokens=17,
        object_dino_dim=1024,
        object_bbox_frames=33,
        v2_object_tokens=4,
        v2_interaction_tokens=4,
        v2_gripper_tokens=4,
        video_attention_mask_mode="first_frame_causal",
    )


@torch.no_grad()
def _smoke_prefill() -> dict:
    video = _make_tiny_dit(object_aware=True).eval()
    action = _make_tiny_dit(object_aware=False).eval()
    mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn=False).eval()
    context = torch.randn(1, 5, 16)
    context_mask = torch.ones(1, 5, dtype=torch.bool)
    pre = video.pre_dit(
        x=torch.randn(1, 4, 9, 7, 14),
        timestep=torch.ones(1),
        context=context,
        context_mask=context_mask,
        fuse_vae_embedding_in_latents=True,
    )
    object_tokens = int(pre["meta"]["object_token_count"])
    tokens_per_frame = int(pre["meta"]["tokens_per_frame"])
    video_mask = video.build_video_to_video_mask(
        video_seq_len=int(pre["tokens"].shape[1]),
        video_tokens_per_frame=tokens_per_frame,
        device=pre["tokens"].device,
        object_token_count=object_tokens,
    )
    cache = mot.prefill_video_cache(
        video_tokens=pre["tokens"],
        video_freqs=pre["freqs"],
        video_t_mod=pre["t_mod"],
        video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
        video_attention_mask=video_mask,
        kv_merge_config={
            "enabled": True,
            "mode": "region_aware_dynamic_block_refine_pool",
            "grid_hw": (7, 14),
            "num_frames": 9,
            "object_token_count": object_tokens,
            "dynamic_refine_region": DYNAMIC_REGION,
            "future_pool_regions": FIXED_REGIONS,
        },
    )
    if object_tokens != 29 or tokens_per_frame != 98:
        raise AssertionError(pre["meta"])
    for layer in cache:
        if tuple(layer["k"].shape) != (1, 383, 32):
            raise AssertionError(tuple(layer["k"].shape))
        if tuple(layer["v"].shape) != (1, 383, 32):
            raise AssertionError(tuple(layer["v"].shape))
        if layer["merge_meta"]["mode"] != "region_aware_dynamic_block_refine_pool":
            raise AssertionError(layer["merge_meta"])
    return {"layers": len(cache), "shape": list(cache[0]["k"].shape)}


def main() -> int:
    torch.manual_seed(0)
    batch = 2
    object_tokens = 29
    frames = 9
    grid_h, grid_w = 7, 14
    dim = 16
    tokens_per_frame = grid_h * grid_w
    seq_len = object_tokens + frames * tokens_per_frame
    k = torch.randn(batch, seq_len, dim, requires_grad=True)
    v_data = torch.zeros(batch, seq_len, dim)
    video_v = v_data[:, object_tokens:].reshape(batch, frames, grid_h, grid_w, dim)
    _set_block_motion(video_v, batch_index=0, block_index=1, frame_indices=range(1, 9), value=3.0)
    _set_block_motion(video_v, batch_index=0, block_index=4, frame_indices=range(1, 2), value=20.0)
    _set_block_motion(video_v, batch_index=0, block_index=8, frame_indices=range(1, 9), value=1.0)
    _set_block_motion(video_v, batch_index=1, block_index=0, frame_indices=range(1, 9), value=4.0)
    _set_block_motion(video_v, batch_index=1, block_index=3, frame_indices=range(1, 9), value=2.0)
    _set_block_motion(video_v, batch_index=1, block_index=7, frame_indices=range(1, 9), value=1.0)
    v = v_data.requires_grad_()

    pooled_k, pooled_v, meta = dynamic_block_refine_pool_video_kv_for_action(
        k,
        v,
        object_token_count=object_tokens,
        num_frames=frames,
        grid_hw=(grid_h, grid_w),
        dynamic_refine_region=DYNAMIC_REGION,
        future_pool_regions=FIXED_REGIONS,
    )

    prefix_current_end = object_tokens + tokens_per_frame
    expected_len = prefix_current_end + (frames - 1) * 32
    if tuple(pooled_k.shape) != (batch, expected_len, dim):
        raise AssertionError(tuple(pooled_k.shape))
    if pooled_v.shape != pooled_k.shape:
        raise AssertionError(tuple(pooled_v.shape))
    if not torch.equal(pooled_k[:, :prefix_current_end], k[:, :prefix_current_end]):
        raise AssertionError("Object prefix or current-frame K changed")
    if not torch.equal(pooled_v[:, :prefix_current_end], v[:, :prefix_current_end]):
        raise AssertionError("Object prefix or current-frame V changed")

    selected = torch.tensor([[1, 4, 8], [0, 3, 7]])
    video_k = k[:, object_tokens:].reshape(batch, frames, grid_h, grid_w, dim)
    expected_parts = [_expected_dynamic(video_k[:, 1], selected)]
    expected_parts.extend(_expected_fixed(video_k[:, 1], region) for region in FIXED_REGIONS)
    expected_first_future = torch.cat(expected_parts, dim=1)
    actual_first_future = pooled_k[:, prefix_current_end : prefix_current_end + 32]
    if not torch.equal(actual_first_future, expected_first_future):
        raise AssertionError("Main Top-3 refinement or fixed-region pooling mismatch")

    video_v_view = v[:, object_tokens:].reshape(batch, frames, grid_h, grid_w, dim)
    expected_second_dynamic = _expected_dynamic(video_v_view[:, 2], selected)
    second_future_start = prefix_current_end + 32
    if not torch.equal(
        pooled_v[:, second_future_start : second_future_start + 18],
        expected_second_dynamic,
    ):
        raise AssertionError("Selected main blocks were not shared across future frames")

    (pooled_k.sum() + pooled_v.sum()).backward()
    future_start = object_tokens + tokens_per_frame
    if not torch.all(k.grad[:, future_start:].abs().sum(dim=-1) > 0):
        raise AssertionError("Every future K token must receive gradient")
    if not torch.all(v.grad[:, future_start:].abs().sum(dim=-1) > 0):
        raise AssertionError("Every future V token must receive gradient")
    if meta["future_pool_tokens_per_frame"] != 32:
        raise AssertionError(meta)
    if meta["dynamic_tokens_per_frame"] != 18:
        raise AssertionError(meta)
    if meta["merged_seq_len"] != 383:
        raise AssertionError(meta)

    current_only_k, current_only_v, current_only_meta = dynamic_block_refine_pool_video_kv_for_action(
        k[:, :prefix_current_end].detach(),
        v[:, :prefix_current_end].detach(),
        object_token_count=object_tokens,
        num_frames=1,
        grid_hw=(grid_h, grid_w),
        dynamic_refine_region=DYNAMIC_REGION,
        future_pool_regions=FIXED_REGIONS,
    )
    if not torch.equal(current_only_k, k[:, :prefix_current_end].detach()):
        raise AssertionError("Current-only K path changed its input")
    if not torch.equal(current_only_v, v[:, :prefix_current_end].detach()):
        raise AssertionError("Current-only V path changed its input")
    if current_only_meta["future_pool_tokens_per_frame"] != 0:
        raise AssertionError(current_only_meta)

    prefill = _smoke_prefill()
    print({"shape": list(pooled_k.shape), "meta": meta, "prefill": prefill})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
