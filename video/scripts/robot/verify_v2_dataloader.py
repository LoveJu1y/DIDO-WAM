#!/usr/bin/env python3
"""Verify Turbo object/gripper V2 dataloader annotation alignment."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath
_entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))
if __name__ == "__main__":
    from video_runtime import bootstrap_data
    bootstrap_data(_EntryPath(__file__).name)


import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.dataset import ODERegressionCSVDataset


DEFAULT_CSV = Path("data/libero_2cam224_33f_stride1_objectgripper_v2/train.csv")
DEFAULT_ANNOTATION_ROOT = None
DEFAULT_OUTPUT_DIR = Path("data/libero_2cam224_33f_stride1_objectgripper_v2/audits/dataloader_verification")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--annotation-root", type=Path, default=DEFAULT_ANNOTATION_ROOT)
    parser.add_argument(
        "--object-bbox-layout",
        choices=("libero_left_half", "robotwin_top_384x320"),
        default="libero_left_half",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--visuals-per-suite", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=448)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse {path}:{line_no}") from exc


def episode_index_from_jsonl_line(line: str) -> int | None:
    marker = '"episode_index":'
    start = line.find(marker)
    if start < 0:
        return None
    start += len(marker)
    while start < len(line) and line[start].isspace():
        start += 1
    end = start
    while end < len(line) and line[end].isdigit():
        end += 1
    if end == start:
        return None
    return int(line[start:end])


def load_episode_index(path: Path, episode_filter: set[int] | None = None) -> dict[int, dict[str, Any]]:
    index: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if episode_filter is not None:
                episode_index = episode_index_from_jsonl_line(line)
                if episode_index not in episode_filter:
                    continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse {path}:{line_no}") from exc
            episode_index = int(record["episode_index"])
            if episode_filter is not None and episode_index not in episode_filter:
                continue
            index[episode_index] = record
    return index


def load_annotation_index(
    root: Path,
    suites: set[str],
    required_keys: set[tuple[str, int]] | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    index: dict[tuple[str, int], dict[str, Any]] = {}
    for suite in sorted(suites):
        episode_filter = None
        if required_keys is not None:
            episode_filter = {episode for dataset, episode in required_keys if dataset == suite}
            if not episode_filter:
                continue
        ann = root / suite / "annotations"
        object_index = load_episode_index(
            ann / "episode_sam3_bboxes_from_dino_final.jsonl",
            episode_filter=episode_filter,
        )
        gripper_index = load_episode_index(
            ann / "episode_gripper_state_bboxes_final.jsonl",
            episode_filter=episode_filter,
        )
        for episode_index in sorted(set(object_index) & set(gripper_index)):
            index[(suite, episode_index)] = {
                "object": object_index[episode_index],
                "gripper": gripper_index[episode_index],
            }
    return index


def dense_boxes(record: dict[str, Any], key: str) -> list[Any]:
    dense = record.get("dense_labels", {})
    if isinstance(dense, dict):
        boxes = dense.get(key)
        if isinstance(boxes, list):
            return boxes
        boxes = dense.get("active_bbox")
        if isinstance(boxes, list):
            return boxes
    raise ValueError(f"Missing dense bbox key={key} for episode {record.get('episode_index')}")


def final_left_half(source: torch.Tensor) -> torch.Tensor:
    out = source.clone()
    out[:, 0] *= 0.5
    out[:, 2] *= 0.5
    return out


def final_robotwin_top_384x320(source: torch.Tensor) -> torch.Tensor:
    out = source.clone()
    out[:, 1] *= 256.0 / 384.0
    out[:, 3] *= 256.0 / 384.0
    return out


def final_from_layout(source: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "libero_left_half":
        return final_left_half(source)
    if layout == "robotwin_top_384x320":
        return final_robotwin_top_384x320(source)
    raise ValueError(f"Unsupported object bbox layout: {layout}")


def denormalize_video_frame(video: torch.Tensor, frame_index: int = 0) -> Image.Image:
    frame = video[:, frame_index].detach().cpu()
    frame = ((frame + 1.0) * 0.5).clamp(0, 1)
    frame = (frame.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(frame)


def draw_box(draw: ImageDraw.ImageDraw, box: torch.Tensor, width: int, height: int, color: tuple[int, int, int], label: str, font) -> None:
    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
    coords = (x1 * width, y1 * height, x2 * width, y2 * height)
    x1p, y1p, x2p, y2p = [int(round(v)) for v in coords]
    if x2p > x1p and y2p > y1p:
        draw.rectangle((x1p, y1p, x2p, y2p), outline=color, width=3)
    else:
        cx = int(round(0.5 * (coords[0] + coords[2])))
        cy = int(round(0.5 * (coords[1] + coords[3])))
        radius = 8
        draw.line((cx - radius, cy - radius, cx + radius, cy + radius), fill=color, width=2)
        draw.line((cx - radius, cy + radius, cx + radius, cy - radius), fill=color, width=2)
    tx, ty = max(2, x1p), max(18, y1p - 16)
    bbox = draw.textbbox((tx, ty), label, font=font)
    draw.rectangle((bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2), fill=(0, 0, 0))
    draw.text((tx, ty), label, fill=color, font=font)


def save_visual(batch: dict[str, Any], sample_index: int, output_path: Path) -> None:
    image = denormalize_video_frame(batch["video"], 0)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw_box(draw, batch["object_bbox_xyxy_final"][0], image.width, image.height, (255, 40, 40), "object", font)
    draw_box(draw, batch["gripper_bbox_xyxy_final"][0], image.width, image.height, (40, 220, 255), "gripper", font)
    draw.rectangle((0, 0, image.width, 24), fill=(0, 0, 0))
    title = (
        f"{batch['dataset_name']} ep={batch['episode_index']} "
        f"start={batch['start_step']} sample={sample_index}"
    )
    draw.text((5, 6), title, fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    suites = set(str(value) for value in df["dataset_name"].unique())
    required_keys = {
        (str(row["dataset_name"]), int(row["episode_index"]))
        for _, row in df[["dataset_name", "episode_index"]].dropna().iterrows()
    }
    annotation_index = load_annotation_index(args.annotation_root, suites, required_keys=required_keys)
    dataset = ODERegressionCSVDataset(
        str(args.csv),
        num_frames=33,
        h=args.height,
        w=args.width,
        object_aware=True,
        object_aware_version="v2_densebbox",
        object_gripper_annotation_root=str(args.annotation_root),
        object_bbox_layout=args.object_bbox_layout,
    )

    sample_indices = sorted(rng.sample(range(len(df)), min(args.num_samples, len(df))))
    visual_counts: dict[str, int] = {}
    checked = []
    max_abs_error = 0.0
    for sample_index in sample_indices:
        row = df.iloc[sample_index]
        batch = dataset[sample_index]
        suite = str(row["dataset_name"])
        episode_index = int(row["episode_index"])
        expected_frame_indices = [int(value) for value in json.loads(row["frame_indices_json"])]
        actual_frame_indices = batch["frame_indices"].tolist()
        if actual_frame_indices != expected_frame_indices:
            raise AssertionError(f"frame_indices mismatch for row {sample_index}")

        records = annotation_index[(suite, episode_index)]
        object_track = dense_boxes(records["object"], "active_bbox")
        gripper_track = dense_boxes(records["gripper"], "gripper_bbox")
        object_expected = torch.tensor(
            [[float(value) for value in object_track[frame_index]] for frame_index in expected_frame_indices],
            dtype=torch.float32,
        )
        gripper_expected = torch.tensor(
            [[float(value) for value in gripper_track[frame_index]] for frame_index in expected_frame_indices],
            dtype=torch.float32,
        )
        for name, expected, actual in (
            ("object_source", object_expected, batch["object_bbox_xyxy_source"]),
            ("gripper_source", gripper_expected, batch["gripper_bbox_xyxy_source"]),
            ("object_final", final_from_layout(object_expected, args.object_bbox_layout), batch["object_bbox_xyxy_final"]),
            ("gripper_final", final_from_layout(gripper_expected, args.object_bbox_layout), batch["gripper_bbox_xyxy_final"]),
        ):
            error = float((expected - actual).abs().max().item())
            max_abs_error = max(max_abs_error, error)
            if error > 1e-6:
                raise AssertionError(f"{name} mismatch for row {sample_index}: max_abs_error={error}")

        if batch["video"].shape != (3, 33, args.height, args.width):
            raise AssertionError(f"Unexpected video shape for row {sample_index}: {tuple(batch['video'].shape)}")
        if batch["object_bbox_traj"].shape != (33, 4) or batch["gripper_bbox_traj"].shape != (33, 4):
            raise AssertionError(f"Unexpected bbox trajectory shape for row {sample_index}")

        suite_visual_count = visual_counts.get(suite, 0)
        if suite_visual_count < args.visuals_per_suite:
            save_visual(batch, sample_index, args.output_dir / "visuals" / f"{suite}_row{sample_index:06d}.png")
            visual_counts[suite] = suite_visual_count + 1

        checked.append(
            {
                "row": int(sample_index),
                "dataset_name": suite,
                "episode_index": episode_index,
                "start_step": int(row["start_step"]),
                "frame_start": int(expected_frame_indices[0]),
                "frame_end": int(expected_frame_indices[-1]),
            }
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    first_batch = next(iter(loader))
    batch_shapes = {
        key: list(first_batch[key].shape)
        for key in (
            "video",
            "object_bbox_traj",
            "gripper_bbox_traj",
            "object_bbox_xyxy_source",
            "gripper_bbox_xyxy_source",
            "object_bbox_xyxy_final",
            "gripper_bbox_xyxy_final",
            "frame_indices",
        )
    }

    report = {
        "csv": str(args.csv),
        "annotation_root": str(args.annotation_root),
        "num_rows": int(len(df)),
        "num_annotations": int(len(dataset.object_gripper_annotations or {})),
        "sample_indices": sample_indices,
        "checked": checked,
        "max_abs_bbox_error": max_abs_error,
        "batch_shapes": batch_shapes,
        "visual_dir": str(args.output_dir / "visuals"),
    }
    report_path = args.output_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
