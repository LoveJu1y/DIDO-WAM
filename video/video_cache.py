"""Packed-cache metadata and ordered identity checks without tensor imports."""

import csv
from itertools import zip_longest
import json
from pathlib import Path


SCHEMA_FIELDS = (
    "token_layernorm", "token_norm", "layers", "token_format",
    "crop_size", "bbox_expand", "object_bbox_layout", "hidden_size",
    "num_register_tokens_skipped", "dtype",
)
IDENTITY_FIELDS = ("dataset_name", "episode_index", "start_step")


def cache_schema(metadata):
    """Validate semantic fields; old LIBERO builders omitted their fixed layout."""
    if not isinstance(metadata, dict):
        raise ValueError("DINO metadata must be a JSON object.")
    schema = dict(metadata)
    schema.setdefault("object_bbox_layout", "libero_left_half")
    for field in SCHEMA_FIELDS:
        if field not in schema:
            raise ValueError(f"DINO metadata missing {field}.")
    normalized = schema["token_layernorm"]
    if type(normalized) is not bool:
        raise ValueError("DINO token_layernorm must be a boolean.")
    if schema["token_norm"] not in (
        ("model.norm", "layer_norm_no_affine") if normalized else ("none",)
    ):
        raise ValueError("DINO token_norm contradicts token_layernorm.")
    layers = schema["layers"]
    if not isinstance(layers, list) or not layers or any(type(x) is not int for x in layers):
        raise ValueError("DINO layers must be a nonempty integer list.")
    for field in ("crop_size", "hidden_size", "num_register_tokens_skipped"):
        if type(schema[field]) is not int or schema[field] < (0 if field == "num_register_tokens_skipped" else 1):
            raise ValueError(f"Invalid DINO {field}.")
    if type(schema["bbox_expand"]) not in (int, float) or not 1 <= schema["bbox_expand"] < float("inf"):
        raise ValueError("Invalid DINO bbox_expand.")
    if schema["object_bbox_layout"] not in ("libero_left_half", "robotwin_top_384x320"):
        raise ValueError("Unsupported DINO object_bbox_layout.")
    if schema["token_format"] != "cls_plus_patch_no_register":
        raise ValueError("Unsupported DINO token_format.")
    if schema["dtype"] not in ("float16", "bfloat16", "float32"):
        raise ValueError("Unsupported DINO dtype.")
    shape = metadata.get("shape")
    if (not isinstance(shape, list) or len(shape) != 4
            or any(type(n) is not int or n < 0 for n in shape)
            or shape[1] != len(layers) or shape[2] != 17 or shape[3] != schema["hidden_size"]):
        raise ValueError("DINO metadata shape disagrees with the token schema.")
    if type(metadata.get("num_cached_rows")) is not int or metadata["num_cached_rows"] != shape[0]:
        raise ValueError("DINO num_cached_rows disagrees with metadata shape.")
    return {field: schema[field] for field in SCHEMA_FIELDS}


def compatible_cache_metadata(inputs):
    """Return validated input semantics, never semantics inferred from merge flags."""
    if not inputs:
        raise ValueError("No DINO cache metadata to merge.")
    first = cache_schema(inputs[0])
    for position, metadata in enumerate(inputs[1:], 1):
        other = cache_schema(metadata)
        for field in SCHEMA_FIELDS:
            if first[field] != other[field]:
                raise ValueError(f"Incompatible DINO cache input {position}: {field}.")
    return first


def validate_cache_index(csv_path, index_path, metadata):
    """Stream identities in tensor row order using bounded memory and no tensors."""
    cache_schema(metadata)
    sentinel = object()
    count = 0
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as csv_file, \
            Path(index_path).open(encoding="utf-8") as index_file:
        rows = csv.DictReader(csv_file)
        fields = rows.fieldnames or []
        has_id = "id" in fields
        has_tuple = all(field in fields for field in IDENTITY_FIELDS)
        if not has_id and not has_tuple:
            raise ValueError("CSV needs id or dataset_name/episode_index/start_step for cache identity.")
        records = (line for line in index_file if line.strip())
        for row_idx, (row, line) in enumerate(zip_longest(rows, records, fillvalue=sentinel)):
            if row is sentinel or line is sentinel:
                raise ValueError(f"DINO CSV/index row count mismatch at row {row_idx}.")
            try:
                record = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid DINO index JSON at row {row_idx}.") from None
            if not isinstance(record, dict) or type(record.get("row_idx")) is not int or record["row_idx"] != row_idx:
                raise ValueError(f"DINO index row_idx mismatch at row {row_idx}.")
            if has_id and (not row["id"] or str(record.get("sample_id", "")) != row["id"]):
                raise ValueError(f"DINO sample_id mismatch at row {row_idx}.")
            if has_tuple:
                try:
                    match = (
                        bool(row["dataset_name"])
                        and row["dataset_name"] == record["dataset_name"]
                        and int(row["episode_index"]) == int(record["episode_index"])
                        and int(row["start_step"]) == int(record["start_step"])
                    )
                except (KeyError, TypeError, ValueError):
                    match = False
                if not match:
                    raise ValueError(f"DINO dataset/episode/start identity mismatch at row {row_idx}.")
            count += 1
    if count != metadata["num_cached_rows"]:
        raise ValueError("DINO CSV/index row count disagrees with metadata.")
    return count


def check_cache_assets(csv_path, cache_root, *, expected_layout=None):
    """Formal training cache preflight: metadata/index only, never tensor contents."""
    root = Path(cache_root)
    try:
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ValueError("DINO metadata.json is unreadable or invalid JSON.") from None
    schema = cache_schema(metadata)
    if not schema["token_layernorm"]:
        raise ValueError("DINOv3 cache must declare token_layernorm=true.")
    if expected_layout and schema["object_bbox_layout"] != expected_layout:
        raise ValueError("DINO cache object_bbox_layout disagrees with training config.")
    if not (root / metadata.get("tensor_file", "dinov3_tokens_float16.pt")).is_file():
        raise ValueError("Missing DINO tensor file.")
    try:
        validate_cache_index(csv_path, root / "index.jsonl", metadata)
    except OSError:
        raise ValueError("DINO CSV/index is unreadable.") from None
    return metadata
