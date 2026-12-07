#!/usr/bin/env python3
"""Build and merge sharded DINOv3 cache for object-gripper V2 clips."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath
_entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))
if __name__ == "__main__":
    from video_runtime import bootstrap_data
    bootstrap_data(_EntryPath(__file__).name)


import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch
from decord import VideoReader
from tqdm import tqdm
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.robot.build_object_gripper_v2_dinov3_cache import (  # noqa: E402
    crop_object_frames,
    extract_tokens,
    normalize_crops,
    write_json,
)
from utils.dataset import ODERegressionCSVDataset  # noqa: E402
from video_runtime import resolve_csv_path
from video_cache import compatible_cache_metadata


DEFAULT_CSV = Path("data/robotwin_384x320_33f_stride1_objectgripper_v2/train.csv")
DEFAULT_ANNOTATION_ROOT = None
DEFAULT_MODEL_PATH = None
DEFAULT_OUTPUT_DIR = Path("data/robotwin_384x320_33f_stride1_objectgripper_v2/dinov3_vitl16_cache")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--annotation-root", type=Path, default=DEFAULT_ANNOTATION_ROOT)
    parser.add_argument(
        "--object-bbox-layout",
        choices=("libero_left_half", "robotwin_top_384x320"),
        default="robotwin_top_384x320",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--bbox-expand", type=float, default=1.25)
    parser.add_argument("--max-samples", type=int, default=0, help="Use <=0 for all rows.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-frames", type=int, default=33)
    parser.add_argument(
        "--frame0-only",
        action="store_true",
        help="Read only clip frame 0 while keeping the full annotation track.",
    )
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-token-layernorm",
        action="store_true",
        help="Store raw DINOv3 hidden states. By default tokens are layer-normalized per token.",
    )
    args = parser.parse_args()
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be positive")
    if args.bbox_expand < 1.0:
        raise ValueError("--bbox-expand must be >= 1.0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num-shards)")
    return args


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def selected_row_indices(csv_path: Path, max_samples: int) -> tuple[int, list[int]]:
    num_rows = len(pd.read_csv(csv_path, usecols=["id"]))
    total_rows = min(num_rows, int(max_samples)) if max_samples > 0 else num_rows
    return num_rows, list(range(total_rows))


def shard_slice(indices: list[int], shard_index: int, num_shards: int) -> list[int]:
    per_shard = math.ceil(len(indices) / num_shards)
    start = shard_index * per_shard
    end = min(len(indices), start + per_shard)
    return indices[start:end]


def shard_prefix(shard_index: int, num_shards: int) -> str:
    width = max(5, len(str(num_shards - 1)))
    return f"shard_{shard_index:0{width}d}_of_{num_shards:0{width}d}"


def write_shard_csv(csv_path: Path, output_dir: Path, row_indices: list[int], prefix: str) -> Path:
    shard_dir = output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_csv = shard_dir / f"{prefix}.csv"
    df = pd.read_csv(csv_path)
    shard_df = df.iloc[row_indices].copy()
    # Moving a CSV must not change the meaning of its relative asset paths.
    for field in ("path", "video_path", "mask_path", "frame0_dino_path"):
        if field in shard_df:
            shard_df[field] = shard_df[field].map(
                lambda value: resolve_csv_path(value, csv_path) if isinstance(value, str) and value else value
            )
    shard_df.insert(0, "original_row_idx", row_indices)
    shard_df.to_csv(shard_csv, index=False)
    return shard_csv


def shard_paths(output_dir: Path, prefix: str, dtype_name: str) -> tuple[Path, Path, Path]:
    shard_dir = output_dir / "shards"
    return (
        shard_dir / f"{prefix}_tokens_{dtype_name}.pt",
        shard_dir / f"{prefix}_index.jsonl",
        shard_dir / f"{prefix}_metadata.json",
    )


def read_first_frame(dataset: ODERegressionCSVDataset, sample: pd.Series) -> torch.Tensor:
    path = Path(dataset._get_video_path(sample))
    frame = VideoReader(path.as_posix()).get_batch([0]).asnumpy()[0]
    return torch.from_numpy(frame).permute(2, 0, 1).float() / 127.5 - 1.0


def build_shard(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, all_indices = selected_row_indices(args.csv, args.max_samples)
    row_indices = shard_slice(all_indices, args.shard_index, args.num_shards)
    prefix = shard_prefix(args.shard_index, args.num_shards)
    tokens_path, index_path, metadata_path = shard_paths(args.output_dir, prefix, args.dtype)
    if tokens_path.exists() and not args.overwrite:
        raise FileExistsError(f"{tokens_path} exists; pass --overwrite to rebuild")

    shard_csv = write_shard_csv(args.csv, args.output_dir, row_indices, prefix)
    dataset = ODERegressionCSVDataset(
        str(shard_csv),
        max_pair=int(1e8),
        num_frames=33 if args.frame0_only else args.num_frames,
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
    output_dtype = dtype_from_name(args.dtype)

    all_tokens = torch.empty(
        (len(dataset), len(args.layers), 17, hidden_size),
        dtype=output_dtype,
        device="cpu",
    )
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", encoding="utf-8") as index_f:
        pending_rows = []
        pending_crops = []
        progress = tqdm(total=len(dataset), desc=prefix)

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
            ).to(dtype=output_dtype, device="cpu")
            for local_batch_index, local_row_idx in enumerate(pending_rows):
                all_tokens[local_row_idx].copy_(tokens[local_batch_index])
                row = dataset.data.iloc[local_row_idx]
                record = {
                    "local_row_idx": int(local_row_idx),
                    "row_idx": int(row["original_row_idx"]),
                    "sample_id": str(row.get("id", row["original_row_idx"])),
                    "dataset_name": str(row.get("dataset_name", "")),
                    "episode_index": int(row.get("episode_index", -1)),
                    "start_step": int(row.get("start_step", -1)),
                }
                index_f.write(json.dumps(record, sort_keys=True) + "\n")
            progress.update(len(pending_rows))
            pending_rows.clear()
            pending_crops.clear()

        for local_row_idx in range(len(dataset)):
            if args.frame0_only:
                row = dataset.data.iloc[local_row_idx]
                targets = dataset._preprocess_object_gripper_v2(row)
                sample = {
                    "video": read_first_frame(dataset, row).unsqueeze(1),
                    "object_bbox_xyxy_final": targets["object_bbox_xyxy_final"],
                }
            else:
                sample = dataset[local_row_idx]
            pending_rows.append(local_row_idx)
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
        "shard_csv": str(shard_csv),
        "annotation_root": str(args.annotation_root),
        "object_bbox_layout": args.object_bbox_layout,
        "model_path": str(args.model_path),
        "layers": list(args.layers),
        "crop_size": int(args.crop_size),
        "bbox_expand": float(args.bbox_expand),
        "dtype": args.dtype,
        "batch_size": int(args.batch_size),
        "shape": list(all_tokens.shape),
        "num_csv_rows": int(pd.read_csv(args.csv, usecols=["id"]).shape[0]),
        "num_selected_rows": len(all_indices),
        "num_cached_rows": len(dataset),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "row_start": int(row_indices[0]) if row_indices else None,
        "row_end_exclusive": int(row_indices[-1] + 1) if row_indices else None,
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
    print(f"saved_shard_tokens={tokens_path}")
    print(f"saved_shard_index={index_path}")
    print(f"saved_shard_metadata={metadata_path}")


def load_index(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def merge_shards(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    num_csv_rows, selected_indices = selected_row_indices(args.csv, args.max_samples)
    total_rows = len(selected_indices)
    final_tokens_path = args.output_dir / f"dinov3_tokens_{args.dtype}.pt"
    final_index_path = args.output_dir / "index.jsonl"
    final_metadata_path = args.output_dir / "metadata.json"
    if final_tokens_path.exists() and not args.overwrite:
        raise FileExistsError(f"{final_tokens_path} exists; pass --overwrite to rebuild")

    shard_metadata = []
    for shard_index in range(args.num_shards):
        prefix = shard_prefix(shard_index, args.num_shards)
        tokens_path, index_path, metadata_path = shard_paths(args.output_dir, prefix, args.dtype)
        if not tokens_path.exists() or not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(f"Missing shard outputs for {prefix}")
        shard_metadata.append(json.loads(metadata_path.read_text(encoding="utf-8")))
    schema = compatible_cache_metadata(shard_metadata)
    if schema["dtype"] != args.dtype:
        raise ValueError("DINO shard dtype disagrees with --dtype.")
    final_tokens = None
    seen = torch.zeros(total_rows, dtype=torch.bool)
    with final_index_path.open("w", encoding="utf-8") as final_index_f:
        for shard_index in range(args.num_shards):
            prefix = shard_prefix(shard_index, args.num_shards)
            tokens_path, index_path, metadata_path = shard_paths(args.output_dir, prefix, args.dtype)
            if not tokens_path.exists() or not index_path.exists() or not metadata_path.exists():
                raise FileNotFoundError(f"Missing shard outputs for {prefix}")
            tokens = torch.load(tokens_path, map_location="cpu")
            if list(tokens.shape) != shard_metadata[shard_index]["shape"] or str(tokens.dtype).removeprefix("torch.") != schema["dtype"]:
                raise ValueError(f"{prefix} tensor shape/dtype disagrees with metadata.")
            rows = load_index(index_path)
            if len(rows) != tokens.shape[0]:
                raise ValueError(f"{prefix} index rows {len(rows)} != token rows {tokens.shape[0]}")
            if final_tokens is None:
                final_tokens = torch.empty((total_rows, *tokens.shape[1:]), dtype=tokens.dtype, device="cpu")
            for local_idx, row in enumerate(rows):
                row_idx = int(row["row_idx"])
                if row_idx < 0 or row_idx >= total_rows:
                    raise ValueError(f"{prefix} row_idx={row_idx} outside total_rows={total_rows}")
                if bool(seen[row_idx]):
                    raise ValueError(f"Duplicate cached row_idx={row_idx}")
                final_tokens[row_idx].copy_(tokens[local_idx])
                seen[row_idx] = True
                final_index_f.write(json.dumps(row, sort_keys=True) + "\n")

    missing = torch.nonzero(~seen, as_tuple=False).flatten().tolist()
    if missing:
        preview = missing[:20]
        raise ValueError(f"Missing {len(missing)} cached rows, first missing={preview}")
    assert final_tokens is not None
    torch.save(final_tokens, final_tokens_path)
    first = shard_metadata[0] if shard_metadata else {}
    metadata = {
        "csv": str(args.csv),
        "annotation_root": first.get("annotation_root"),
        "model_path": first.get("model_path"),
        "batch_size": first.get("batch_size"),
        "shape": list(final_tokens.shape),
        "num_csv_rows": int(num_csv_rows),
        "num_cached_rows": int(total_rows),
        "num_shards": int(args.num_shards),
        **schema,
        "tensor_file": final_tokens_path.name,
        "tokens_path": str(final_tokens_path),
        "index_path": str(final_index_path),
        "shards": shard_metadata,
    }
    write_json(final_metadata_path, metadata)
    print(f"saved_tokens={final_tokens_path}")
    print(f"saved_index={final_index_path}")
    print(f"saved_metadata={final_metadata_path}")
    print(f"shape={tuple(final_tokens.shape)} dtype={final_tokens.dtype}")


def main() -> None:
    args = parse_args()
    if args.merge_only:
        merge_shards(args)
    else:
        build_shard(args)


if __name__ == "__main__":
    main()
