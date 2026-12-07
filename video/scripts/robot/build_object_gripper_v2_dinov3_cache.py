#!/usr/bin/env python3
"""Build packed DINOv3 CLS+patch token cache for Turbo object-gripper V2 clips."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath
_entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))
if __name__ == "__main__":
    from video_runtime import bootstrap_data
    bootstrap_data(_EntryPath(__file__).name)


import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.dataset import ODERegressionCSVDataset


DEFAULT_CSV = Path("data/libero_2cam224_33f_stride1_objectgripper_v2/train.csv")
DEFAULT_ANNOTATION_ROOT = None
DEFAULT_MODEL_PATH = None
DEFAULT_OUTPUT_DIR = Path("data/libero_2cam224_33f_stride1_objectgripper_v2/dinov3_vitl16_cache")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--annotation-root", type=Path, default=DEFAULT_ANNOTATION_ROOT)
    parser.add_argument(
        "--object-bbox-layout",
        choices=("libero_left_half", "robotwin_top_384x320"),
        default="libero_left_half",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--bbox-expand", type=float, default=1.25)
    parser.add_argument("--max-samples", type=int, default=0, help="Use <=0 for all rows.")
    parser.add_argument("--smoke", action="store_true", help="Shortcut for --max-samples 20 and smoke output dir.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--no-token-layernorm",
        action="store_true",
        help="Store raw DINOv3 hidden states. By default tokens are layer-normalized per token.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-frames", type=int, default=33)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=448)
    args = parser.parse_args()

    if args.smoke:
        if args.max_samples <= 0:
            args.max_samples = 20
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = DEFAULT_OUTPUT_DIR.with_name(DEFAULT_OUTPUT_DIR.name + "_smoke20")
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be positive")
    if args.bbox_expand < 1.0:
        raise ValueError("--bbox-expand must be >= 1.0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    return args


def expand_xyxy(box: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return box
    x1, y1, x2, y2 = box.unbind(dim=0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    width = (x2 - x1) * scale
    height = (y2 - y1) * scale
    expanded = torch.stack(
        (
            cx - 0.5 * width,
            cy - 0.5 * height,
            cx + 0.5 * width,
            cy + 0.5 * height,
        )
    )
    return expanded.clamp(0.0, 1.0)


def crop_object_frames(video: torch.Tensor, boxes_xyxy: torch.Tensor, crop_size: int, bbox_expand: float) -> torch.Tensor:
    if video.ndim != 4:
        raise ValueError(f"Expected video [C,T,H,W], got {tuple(video.shape)}")
    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[-1] != 4:
        raise ValueError(f"Expected boxes [T,4], got {tuple(boxes_xyxy.shape)}")

    _, _, height, width = video.shape
    frame = ((video[:, 0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
    box = expand_xyxy(boxes_xyxy[0].to(dtype=torch.float32).clamp(0.0, 1.0), bbox_expand)
    x1, y1, x2, y2 = box.tolist()
    left = int(torch.floor(torch.tensor(x1 * width)).item())
    top = int(torch.floor(torch.tensor(y1 * height)).item())
    right = int(torch.ceil(torch.tensor(x2 * width)).item())
    bottom = int(torch.ceil(torch.tensor(y2 * height)).item())
    left = max(0, min(left, width - 1))
    top = max(0, min(top, height - 1))
    right = max(left + 1, min(right, width))
    bottom = max(top + 1, min(bottom, height))
    crop = frame[:, top:bottom, left:right].unsqueeze(0)
    return F.interpolate(crop, size=(crop_size, crop_size), mode="bilinear", align_corners=False).squeeze(0)


def normalize_crops(crops: torch.Tensor) -> torch.Tensor:
    mean = crops.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = crops.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (crops - mean) / std


@torch.no_grad()
def extract_tokens(
    model,
    crops: torch.Tensor,
    layers: list[int],
    num_register_tokens: int,
    normalize_tokens: bool,
) -> torch.Tensor:
    outputs = model(pixel_values=crops, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    selected = []
    for layer in layers:
        index = layer if layer >= 0 else len(hidden_states) + layer
        if index < 0 or index >= len(hidden_states):
            raise ValueError(f"DINOv3 layer {layer} out of range for {len(hidden_states)} hidden states")
        hidden = hidden_states[index]
        cls = hidden[:, 0:1]
        patch = hidden[:, 1 + num_register_tokens :]
        if patch.shape[1] != 16:
            raise ValueError(f"Expected 16 DINOv3 patch tokens, got {patch.shape[1]} at layer {layer}")
        tokens = torch.cat([cls, patch], dim=1)
        if normalize_tokens:
            if hasattr(model, "norm"):
                tokens = model.norm(tokens.float()).to(dtype=tokens.dtype)
            else:
                tokens = F.layer_norm(tokens.float(), (tokens.shape[-1],)).to(dtype=tokens.dtype)
        selected.append(tokens)
    return torch.stack(selected, dim=1)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = args.output_dir / f"dinov3_tokens_{args.dtype}.pt"
    index_path = args.output_dir / "index.jsonl"
    metadata_path = args.output_dir / "metadata.json"
    if tokens_path.exists() and not args.overwrite:
        raise FileExistsError(f"{tokens_path} exists; pass --overwrite to rebuild")

    dataset = ODERegressionCSVDataset(
        str(args.csv),
        max_pair=args.max_samples if args.max_samples > 0 else int(1e8),
        num_frames=args.num_frames,
        h=args.height,
        w=args.width,
        object_aware=True,
        object_aware_version="v2_densebbox",
        object_gripper_annotation_root=str(args.annotation_root),
        object_bbox_layout=args.object_bbox_layout,
    )

    device = torch.device(args.device)
    model = AutoModel.from_pretrained(str(args.model_path), trust_remote_code=True).to(device)
    model.eval()
    model.requires_grad_(False)
    num_register_tokens = int(getattr(model.config, "num_register_tokens", 4))
    hidden_size = int(getattr(model.config, "hidden_size", 1024))

    output_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    sample_count = len(dataset)
    if args.max_samples > 0:
        sample_count = min(sample_count, int(args.max_samples))
    all_tokens = torch.empty(
        (sample_count, len(args.layers), 17, hidden_size),
        dtype=output_dtype,
        device="cpu",
    )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", encoding="utf-8") as index_f:
        pending_rows = []
        pending_crops = []
        progress = tqdm(total=sample_count, desc="DINOv3 cache")

        def flush_pending() -> None:
            if not pending_rows:
                return
            crops = normalize_crops(torch.stack(pending_crops, dim=0)).to(device=device, dtype=torch.float32)
            tokens = extract_tokens(
                model=model,
                crops=crops,
                layers=list(args.layers),
                num_register_tokens=num_register_tokens,
                normalize_tokens=not args.no_token_layernorm,
            )
            tokens = tokens.to(dtype=output_dtype, device="cpu")
            for local_index, row_idx in enumerate(pending_rows):
                all_tokens[row_idx].copy_(tokens[local_index])
                row = dataset.data.iloc[row_idx]
                record = {
                    "row_idx": row_idx,
                    "sample_id": str(row.get("id", row_idx)),
                    "dataset_name": str(row.get("dataset_name", "")),
                    "episode_index": int(row.get("episode_index", -1)),
                    "start_step": int(row.get("start_step", -1)),
                }
                index_f.write(json.dumps(record, sort_keys=True) + "\n")
            progress.update(len(pending_rows))
            pending_rows.clear()
            pending_crops.clear()

        for row_idx in range(sample_count):
            sample = dataset[row_idx]
            pending_rows.append(row_idx)
            pending_crops.append(
                crop_object_frames(
                    video=sample["video"],
                    boxes_xyxy=sample["object_bbox_xyxy_final"],
                    crop_size=args.crop_size,
                    bbox_expand=float(args.bbox_expand),
                )
            )
            if len(pending_rows) >= args.batch_size:
                flush_pending()
        flush_pending()
        progress.close()

    torch.save(all_tokens, tokens_path)
    metadata = {
        "csv": str(args.csv),
        "annotation_root": str(args.annotation_root),
        "object_bbox_layout": args.object_bbox_layout,
        "model_path": str(args.model_path),
        "layers": list(args.layers),
        "crop_size": int(args.crop_size),
        "bbox_expand": float(args.bbox_expand),
        "dtype": args.dtype,
        "batch_size": int(args.batch_size),
        "shape": list(all_tokens.shape),
        "num_csv_rows": int(len(dataset)),
        "num_cached_rows": int(sample_count),
        "hidden_size": hidden_size,
        "num_register_tokens_skipped": num_register_tokens,
        "token_format": "cls_plus_patch_no_register",
        "token_layernorm": not args.no_token_layernorm,
        "token_norm": "model.norm" if not args.no_token_layernorm and hasattr(model, "norm") else (
            "layer_norm_no_affine" if not args.no_token_layernorm else "none"
        ),
        "tokens_path": str(tokens_path),
        "index_path": str(index_path),
    }
    write_json(metadata_path, metadata)

    print(f"saved_tokens={tokens_path}")
    print(f"saved_index={index_path}")
    print(f"saved_metadata={metadata_path}")
    print(f"shape={tuple(all_tokens.shape)} dtype={all_tokens.dtype}")


if __name__ == "__main__":
    main()
