#!/usr/bin/env python3
"""Smoke-test DIDO object-aware V2 attention mask semantics."""

from __future__ import annotations

import argparse

import torch

from dido.models.wan22.wan_video_dit import WanVideoDiT


def _assert_all(name: str, value: torch.Tensor) -> None:
    if not bool(value.all().item()):
        raise AssertionError(name)


def _assert_none(name: str, value: torch.Tensor) -> None:
    if bool(value.any().item()):
        raise AssertionError(name)


def build_mot_attention_mask(
    video_mask: torch.Tensor,
    action_seq_len: int,
    video_tokens_per_frame: int,
    object_token_count: int,
) -> torch.Tensor:
    video_seq_len = int(video_mask.shape[0])
    total_seq_len = video_seq_len + action_seq_len
    mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool)
    mask[:video_seq_len, :video_seq_len] = video_mask
    mask[video_seq_len:, video_seq_len:] = True
    real_video_seq_len = video_seq_len - object_token_count
    first_frame_tokens = min(video_tokens_per_frame, real_video_seq_len)
    visible_video_tokens = object_token_count + first_frame_tokens
    mask[video_seq_len:, :visible_video_tokens] = True
    return mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--object-tokens", type=int, default=29)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--tokens-per-frame", type=int, default=6)
    parser.add_argument("--action-tokens", type=int, default=8)
    args = parser.parse_args()

    object_tokens = int(args.object_tokens)
    tokens_per_frame = int(args.tokens_per_frame)
    real_video_tokens = int(args.frames) * tokens_per_frame
    video_seq_len = object_tokens + real_video_tokens
    first_start = object_tokens
    first_end = object_tokens + tokens_per_frame
    future_start = first_end

    video_expert = object.__new__(WanVideoDiT)
    video_expert.video_attention_mask_mode = "first_frame_causal"
    video_mask = video_expert.build_video_to_video_mask(
        video_seq_len=video_seq_len,
        video_tokens_per_frame=tokens_per_frame,
        device=torch.device("cpu"),
        object_token_count=object_tokens,
    )

    _assert_all("prefix rows must see prefix", video_mask[:object_tokens, :object_tokens])
    _assert_all("prefix rows must see current frame", video_mask[:object_tokens, first_start:first_end])
    _assert_none("prefix rows must not see future frames", video_mask[:object_tokens, future_start:])

    _assert_all("current-frame rows must see prefix", video_mask[first_start:first_end, :object_tokens])
    _assert_none(
        "current-frame rows must not see future frames",
        video_mask[first_start:first_end, future_start:],
    )
    _assert_all("future rows keep full video visibility", video_mask[future_start:, :video_seq_len])

    mot_mask = build_mot_attention_mask(
        video_mask=video_mask,
        action_seq_len=int(args.action_tokens),
        video_tokens_per_frame=tokens_per_frame,
        object_token_count=object_tokens,
    )
    action_rows = mot_mask[video_seq_len:, :]
    _assert_all("action rows must see prefix", action_rows[:, :object_tokens])
    _assert_all("action rows must see current frame", action_rows[:, first_start:first_end])
    _assert_none("action rows must not see future frames", action_rows[:, future_start:video_seq_len])
    _assert_all("action rows must see action tokens", action_rows[:, video_seq_len:])

    print(
        {
            "object_tokens": object_tokens,
            "real_video_tokens": real_video_tokens,
            "tokens_per_frame": tokens_per_frame,
            "action_tokens": int(args.action_tokens),
            "video_mask_shape": list(video_mask.shape),
            "mot_mask_shape": list(mot_mask.shape),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
