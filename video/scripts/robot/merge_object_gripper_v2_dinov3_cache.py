#!/usr/bin/env python3
"""Merge base and extra packed DINOv3 caches for a merged Turbo V2 CSV."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath
_entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))
if __name__ == "__main__":
    from video_runtime import bootstrap_data
    bootstrap_data(_EntryPath(__file__).name)


import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from video_cache import compatible_cache_metadata


DEFAULT_CSV = Path("data/libero_2cam224_33f_stride1_objectgripper_v2_fastwamtemplate_mug_t7t8_s12/train.csv")
DEFAULT_BASE_CACHE = Path("data/libero_2cam224_33f_stride1_objectgripper_v2/dinov3_vitl16_cache")
DEFAULT_EXTRA_CACHE = Path("data/libero_2cam224_33f_stride1_objectgripper_v2_mug_t7t8_s12_extra/dinov3_vitl16_cache")
DEFAULT_OUTPUT_DIR = Path("data/libero_2cam224_33f_stride1_objectgripper_v2_fastwamtemplate_mug_t7t8_s12/dinov3_vitl16_cache")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--base-cache", type=Path, default=DEFAULT_BASE_CACHE)
    parser.add_argument("--extra-cache", type=Path, default=DEFAULT_EXTRA_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def sample_key_from_row(row: dict[str, str]) -> tuple[str, int, int]:
    return (
        str(row["dataset_name"]),
        int(row["episode_index"]),
        int(row["start_step"]),
    )


def sample_key_from_record(record: dict) -> tuple[str, int, int]:
    return (
        str(record["dataset_name"]),
        int(record["episode_index"]),
        int(record["start_step"]),
    )


def load_cache(cache_root: Path) -> tuple[torch.Tensor, dict, dict[tuple[str, int, int], int]]:
    metadata_path = cache_root / "metadata.json"
    index_path = cache_root / "index.jsonl"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"Missing index: {index_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tensor_name = metadata.get("tensor_file", "dinov3_tokens_float16.pt")
    tensor_path = cache_root / tensor_name
    if not tensor_path.exists():
        raise FileNotFoundError(f"Missing tensor: {tensor_path}")
    tokens = torch.load(tensor_path, map_location="cpu")
    if not isinstance(tokens, torch.Tensor):
        raise TypeError(f"Expected tensor cache at {tensor_path}, got {type(tokens)!r}")
    key_to_index: dict[tuple[str, int, int], int] = {}
    with index_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            record = json.loads(line)
            key = sample_key_from_record(record)
            row_idx = int(record["row_idx"])
            if key in key_to_index:
                raise ValueError(f"Duplicate cache key {key} in {index_path}:{line_no}")
            key_to_index[key] = row_idx
    return tokens.contiguous(), metadata, key_to_index


def main() -> None:
    args = parse_args()
    input_metadata = [
        json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        for root in (args.base_cache, args.extra_cache)
    ]
    schema = compatible_cache_metadata(input_metadata)
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.output_dir} exists; pass --overwrite")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.csv)
    base_tokens, base_meta, base_index = load_cache(args.base_cache)
    extra_tokens, extra_meta, extra_index = load_cache(args.extra_cache)
    for tokens, metadata in ((base_tokens, base_meta), (extra_tokens, extra_meta)):
        if list(tokens.shape) != metadata["shape"] or str(tokens.dtype).removeprefix("torch.") != schema["dtype"]:
            raise ValueError("DINO input tensor shape/dtype disagrees with metadata.")
    if tuple(base_tokens.shape[1:]) != tuple(extra_tokens.shape[1:]):
        raise ValueError(f"Cache token shape mismatch: {tuple(base_tokens.shape)} vs {tuple(extra_tokens.shape)}")
    if base_tokens.dtype != extra_tokens.dtype:
        raise ValueError(f"Cache dtype mismatch: {base_tokens.dtype} vs {extra_tokens.dtype}")

    merged = torch.empty((len(rows), *base_tokens.shape[1:]), dtype=base_tokens.dtype)
    source_counts = {"base": 0, "extra": 0}
    index_records = []
    for row_idx, row in enumerate(rows):
        key = sample_key_from_row(row)
        if key in base_index:
            merged[row_idx].copy_(base_tokens[base_index[key]])
            source = "base"
        elif key in extra_index:
            merged[row_idx].copy_(extra_tokens[extra_index[key]])
            source = "extra"
        else:
            raise KeyError(f"No DINO cache entry for merged CSV row {row_idx}: {key}")
        source_counts[source] += 1
        index_records.append(
            {
                "row_idx": row_idx,
                "sample_id": str(row.get("id", row_idx)),
                "dataset_name": key[0],
                "episode_index": key[1],
                "start_step": key[2],
                "source_cache": source,
            }
        )

    tensor_name = base_meta.get("tensor_file", "dinov3_tokens_float16.pt")
    torch.save(merged, args.output_dir / tensor_name)
    with (args.output_dir / "index.jsonl").open("w", encoding="utf-8") as handle:
        for record in index_records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    metadata = dict(base_meta)
    metadata.update(schema)
    metadata.update(
        {
            "csv": str(args.csv),
            "base_cache": str(args.base_cache),
            "extra_cache": str(args.extra_cache),
            "output_dir": str(args.output_dir),
            "num_csv_rows": len(rows),
            "num_cached_rows": len(rows),
            "shape": list(merged.shape),
            "source_counts": source_counts,
            "tensor_file": tensor_name,
            "tokens_path": str(args.output_dir / tensor_name),
            "index_path": str(args.output_dir / "index.jsonl"),
        }
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"shape": list(merged.shape), "dtype": str(merged.dtype), "source_counts": source_counts}, indent=2))


if __name__ == "__main__":
    main()
