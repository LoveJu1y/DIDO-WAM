#!/usr/bin/env python3
"""Export Libero LeRobot clips into a Turbo-friendly smoke dataset.

This exporter is intentionally model-free. It reads raw Libero/LeRobot videos
plus bbox annotations, writes short clips and ROI masks, and creates:

- `manifest.jsonl` for inspection/debugging
- `train.csv` for Turbo training dataloaders

The first target is a 5-frame smoke dataset for Wan2.2 TI2V training.
"""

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
from pathlib import Path
from typing import Any

import imageio
import numpy as np
from PIL import Image


DEFAULT_DATASETS = (
    "libero_goal_no_noops_1.0.0_lerobot",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Root directory containing Libero LeRobot dataset folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for clips, masks, manifest, and train.csv.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Dataset folder names under --data-root.",
    )
    parser.add_argument(
        "--annotation-name",
        default="episode_sam3_bboxes_from_dino_final.jsonl",
        help="Annotation JSONL file under each dataset's annotations directory.",
    )
    parser.add_argument(
        "--camera-key",
        default="observation.images.image",
        help="Camera key to export. Used as the primary camera when --camera-keys is not set.",
    )
    parser.add_argument(
        "--camera-keys",
        nargs="+",
        default=None,
        help=(
            "Optional camera keys to export and concatenate, e.g. "
            "observation.images.image observation.images.wrist_image. "
            "If omitted, exports --camera-key only."
        ),
    )
    parser.add_argument(
        "--concat-multi-camera",
        choices=("horizontal", "vertical"),
        default="horizontal",
        help="How to concatenate multiple camera streams after per-camera resize.",
    )
    parser.add_argument(
        "--camera-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
        help="Optional per-camera resize before concatenation, e.g. 224 224.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=5,
        help="Number of frames per exported clip. Wan-compatible values satisfy 4k+1.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=2,
        help="Environment-step stride between clip frames.",
    )
    parser.add_argument(
        "--samples-per-episode",
        type=int,
        default=1,
        help="Maximum number of start positions to export from each episode.",
    )
    parser.add_argument(
        "--samples-per-episode-by-dataset",
        nargs="*",
        default=[],
        help="Optional per-dataset caps, e.g. dataset_a=2 dataset_b=4.",
    )
    parser.add_argument(
        "--sample-step-stride",
        type=int,
        default=16,
        help="Stride between candidate clip start steps within an episode.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Global cap on exported samples. Use <=0 for no cap.",
    )
    parser.add_argument(
        "--max-samples-per-dataset",
        type=int,
        default=0,
        help="Per-dataset export cap. Use <=0 for no per-dataset cap.",
    )
    parser.add_argument(
        "--pad-short-clips",
        action="store_true",
        help="Export one padded clip from episodes shorter than --num-frames by repeating the last frame.",
    )
    parser.add_argument(
        "--bbox-pad-px",
        type=int,
        default=0,
        help="Optional pixel padding around each bbox before rasterization.",
    )
    parser.add_argument(
        "--bbox-scale",
        type=float,
        default=1.25,
        help="Scale bbox width and height around its center before rasterization.",
    )
    parser.add_argument(
        "--bbox-format",
        choices=("yxyx", "xyxy"),
        default="yxyx",
        help="Normalized bbox coordinate order used by the annotation file.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=8.0,
        help="FPS for exported short mp4 clips.",
    )
    parser.add_argument(
        "--path-mode",
        choices=("absolute", "relative"),
        default="absolute",
        help="How to write clip/mask paths into train.csv.",
    )
    parser.add_argument(
        "--write-overlays",
        action="store_true",
        help="Also write mask-overlay mp4s for quick visual inspection.",
    )
    parser.add_argument(
        "--episode-indices",
        type=int,
        nargs="+",
        default=None,
        help="Optional whitelist of episode indices to export.",
    )
    parser.add_argument(
        "--start-steps",
        type=int,
        nargs="+",
        default=None,
        help="Optional whitelist of start steps to export.",
    )
    return parser.parse_args()


def parse_dataset_int_map(items: list[str]) -> dict[str, int]:
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=VALUE in --samples-per-episode-by-dataset, got {item!r}")
        name, value = item.split("=", 1)
        result[name] = int(value)
    return result


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse {path}:{line_no}") from exc


def find_video_path(dataset_dir: Path, record: dict[str, Any], camera_key: str) -> Path | None:
    raw = record.get("video_path")
    if raw:
        candidate = Path(raw)
        record_camera_key = record.get("camera_key")
        raw_matches_camera = record_camera_key == camera_key or camera_key in candidate.parts
        if raw_matches_camera and candidate.exists():
            return candidate

    episode_index = int(record["episode_index"])
    candidate = dataset_dir / "videos" / "chunk-000" / camera_key / f"episode_{episode_index:06d}.mp4"
    if candidate.exists():
        return candidate
    return None


def get_camera_keys(args: argparse.Namespace) -> list[str]:
    if args.camera_keys:
        return list(args.camera_keys)
    return [args.camera_key]


def get_normalized_boxes(record: dict[str, Any], step: int) -> list[list[float]]:
    boxes = []
    dense = record.get("dense_labels", {})
    if isinstance(dense, dict):
        for key in ("active_bbox", "active_bbox2"):
            active = dense.get(key)
            if isinstance(active, list) and 0 <= step < len(active):
                box = active[step]
                if box:
                    boxes.append([float(x) for x in box])

    if boxes:
        return boxes

    for item in record.get("step_bboxes", []):
        if int(item.get("step", -1)) == step:
            box = item.get("bbox_2d")
            if box:
                boxes.append([float(x) for x in box])
    return boxes


def rasterize_boxes(
    record: dict[str, Any],
    frame_indices: list[int],
    height: int,
    width: int,
    pad_px: int,
    bbox_scale: float,
    bbox_format: str,
) -> np.ndarray:
    masks = np.zeros((len(frame_indices), height, width), dtype=np.uint8)
    for out_idx, step in enumerate(frame_indices):
        boxes = get_normalized_boxes(record, step)
        if not boxes:
            continue
        for box in boxes:
            if bbox_format == "yxyx":
                y1, x1, y2, x2 = box
            elif bbox_format == "xyxy":
                x1, y1, x2, y2 = box
            else:
                raise ValueError(f"Unsupported bbox format: {bbox_format}")

            if bbox_scale <= 0:
                raise ValueError(f"--bbox-scale must be positive, got {bbox_scale}")
            if bbox_scale != 1.0:
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                half_w = 0.5 * (x2 - x1) * bbox_scale
                half_h = 0.5 * (y2 - y1) * bbox_scale
                x1, x2 = cx - half_w, cx + half_w
                y1, y2 = cy - half_h, cy + half_h

            x1_i = int(np.floor(x1 * width)) - pad_px
            x2_i = int(np.ceil(x2 * width)) + pad_px
            y1_i = int(np.floor(y1 * height)) - pad_px
            y2_i = int(np.ceil(y2 * height)) + pad_px
            x1_i = int(np.clip(x1_i, 0, width))
            x2_i = int(np.clip(x2_i, 0, width))
            y1_i = int(np.clip(y1_i, 0, height))
            y2_i = int(np.clip(y2_i, 0, height))
            if x2_i > x1_i and y2_i > y1_i:
                masks[out_idx, y1_i:y2_i, x1_i:x2_i] = 1
    return masks


def read_frames(video_path: Path, frame_indices: list[int]) -> list[np.ndarray]:
    try:
        with imageio.get_reader(video_path) as reader:
            return [np.asarray(reader.get_data(idx), dtype=np.uint8) for idx in frame_indices]
    except Exception:
        pass

    requested = set(frame_indices)
    max_index = max(requested)
    frames_by_index = {}
    last_frame = None
    with imageio.get_reader(video_path) as reader:
        try:
            for idx, frame in enumerate(reader):
                last_frame = np.asarray(frame, dtype=np.uint8)
                if idx in requested:
                    frames_by_index[idx] = last_frame
                if idx >= max_index:
                    break
        except Exception:
            if last_frame is None:
                raise

    if last_frame is None:
        raise ValueError(f"Failed to read any frames from {video_path}")
    return [frames_by_index.get(idx, last_frame).copy() for idx in frame_indices]


def resize_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


def concat_camera_frames(camera_frames: list[list[np.ndarray]], concat_mode: str) -> list[np.ndarray]:
    if len(camera_frames) == 1:
        return camera_frames[0]
    axis = 1 if concat_mode == "horizontal" else 0
    return [np.concatenate(frames_at_t, axis=axis) for frames_at_t in zip(*camera_frames)]


def make_primary_camera_mask(
    record: dict[str, Any],
    frame_indices: list[int],
    primary_height: int,
    primary_width: int,
    output_height: int,
    output_width: int,
    pad_px: int,
    bbox_scale: float,
    bbox_format: str,
) -> np.ndarray:
    primary_masks = rasterize_boxes(
        record=record,
        frame_indices=frame_indices,
        height=primary_height,
        width=primary_width,
        pad_px=pad_px,
        bbox_scale=bbox_scale,
        bbox_format=bbox_format,
    )
    if primary_height == output_height and primary_width == output_width:
        return primary_masks

    masks = np.zeros((len(frame_indices), output_height, output_width), dtype=np.uint8)
    masks[:, :primary_height, :primary_width] = primary_masks
    return masks


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(path, frames, fps=fps, format="FFMPEG", codec="libx264")
        return
    except ImportError:
        pass

    try:
        imageio.mimsave(path, frames, fps=fps, codec="h264")
    except Exception:
        imageio.mimsave(path, frames, fps=fps, codec="mpeg4")


def write_overlay(path: Path, frames: list[np.ndarray], masks: np.ndarray, fps: float) -> None:
    overlay_frames = []
    color = np.array([255, 32, 32], dtype=np.float32)
    alpha = 0.35
    for frame, mask in zip(frames, masks):
        out = frame.astype(np.float32).copy()
        mask_bool = mask.astype(bool)
        out[mask_bool] = (1.0 - alpha) * out[mask_bool] + alpha * color
        overlay_frames.append(np.clip(out, 0, 255).astype(np.uint8))
    write_video(path, overlay_frames, fps)


def make_start_steps(
    num_steps: int,
    num_frames: int,
    frame_stride: int,
    sample_step_stride: int,
    pad_short_clips: bool,
) -> list[int]:
    if num_steps <= 0:
        return []
    if pad_short_clips and num_steps < num_frames:
        return [0]

    last_offset = (num_frames - 1) * frame_stride
    max_start = num_steps - 1 - last_offset
    if max_start < 0:
        return []
    return list(range(0, max_start + 1, max(1, sample_step_stride)))


def get_episode_instruction(dataset_dir: Path, record: dict[str, Any]) -> str:
    instruction = record.get("instruction")
    if isinstance(instruction, str) and instruction:
        return instruction

    episodes_path = dataset_dir / "meta" / "episodes.jsonl"
    if episodes_path.exists():
        episode_index = int(record["episode_index"])
        try:
            for line in episodes_path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                row = json.loads(line)
                if int(row.get("episode_index", -1)) != episode_index:
                    continue
                tasks = row.get("tasks")
                if isinstance(tasks, list) and tasks:
                    task = tasks[0]
                    if isinstance(task, str) and task:
                        return task
        except Exception:
            pass

    tasks_path = dataset_dir / "meta" / "tasks.jsonl"
    parquet_path = dataset_dir / "data" / "chunk-000" / f"episode_{int(record['episode_index']):06d}.parquet"
    if not tasks_path.exists() or not parquet_path.exists():
        return ""

    try:
        import pandas as pd

        task_rows = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line]
        tasks_by_index = {int(row["task_index"]): row["task"] for row in task_rows}
        df = pd.read_parquet(parquet_path, columns=["task_index"])
        task_index = int(df["task_index"].iloc[0])
        return tasks_by_index.get(task_index, "")
    except Exception:
        return ""


def get_samples_per_episode(args: argparse.Namespace, dataset_name: str) -> int:
    return args.samples_per_episode_by_dataset_map.get(dataset_name, args.samples_per_episode)


def maybe_relpath(path: Path, output_dir: Path, path_mode: str) -> str:
    if path_mode == "relative":
        return str(path.relative_to(output_dir))
    return str(path.resolve())


def csv_row_from_manifest(manifest: dict[str, Any], output_dir: Path, path_mode: str) -> dict[str, Any]:
    clip_path = output_dir / manifest["video_path"]
    mask_path = output_dir / manifest["roi_mask_path"]
    return {
        "id": manifest["id"],
        "text": manifest["caption"],
        "path": maybe_relpath(clip_path, output_dir, path_mode),
        "video_path": maybe_relpath(clip_path, output_dir, path_mode),
        "mask_path": maybe_relpath(mask_path, output_dir, path_mode),
        "num_frames": manifest["num_frames"],
        "width": manifest["width"],
        "height": manifest["height"],
        "fps": manifest["fps"],
        "dataset_name": manifest["dataset_name"],
        "episode_index": manifest["episode_index"],
        "start_step": manifest["start_step"],
        "frame_stride": manifest["frame_stride"],
        "frame_indices_json": json.dumps(manifest["frame_indices"]),
        "camera_key": manifest["camera_key"],
        "source_video_path": manifest["source_video_path"],
        "camera_keys_json": json.dumps(manifest["camera_keys"]),
        "source_video_paths_json": json.dumps(manifest["source_video_paths"]),
        "concat_multi_camera": manifest["concat_multi_camera"],
        "roi_mask_sum": manifest["roi_mask_sum"],
    }


def export_dataset(
    args: argparse.Namespace,
    dataset_name: str,
    manifest_f,
    csv_writer: csv.DictWriter,
    count: int,
) -> int:
    dataset_dir = args.data_root / dataset_name
    annotation_path = dataset_dir / "annotations" / args.annotation_name
    if not annotation_path.exists():
        print(f"[skip] Missing annotation file: {annotation_path}")
        return count

    camera_keys = get_camera_keys(args)
    primary_camera_key = camera_keys[0]

    dataset_count = 0
    for record in iter_jsonl(annotation_path):
        if args.max_samples > 0 and count >= args.max_samples:
            return count
        if args.max_samples_per_dataset > 0 and dataset_count >= args.max_samples_per_dataset:
            return count
        if record.get("camera_key") and record["camera_key"] != primary_camera_key:
            continue
        episode_index = int(record["episode_index"])
        if args.episode_indices is not None and episode_index not in set(args.episode_indices):
            continue

        video_paths = []
        missing_camera_key = None
        for camera_key in camera_keys:
            video_path = find_video_path(dataset_dir, record, camera_key)
            if video_path is None:
                missing_camera_key = camera_key
                break
            video_paths.append(video_path)
        if missing_camera_key is not None:
            print(
                f"[skip] Missing video for {dataset_name} episode {record.get('episode_index')} "
                f"camera {missing_camera_key}"
            )
            continue

        num_steps = int(record.get("num_steps", 0))
        starts = make_start_steps(
            num_steps,
            args.num_frames,
            args.frame_stride,
            args.sample_step_stride,
            args.pad_short_clips,
        )
        if args.start_steps is not None:
            start_step_whitelist = set(args.start_steps)
            starts = [start for start in starts if start in start_step_whitelist]
        samples_per_episode = get_samples_per_episode(args, dataset_name)
        if samples_per_episode > 0:
            starts = starts[:samples_per_episode]

        for start_step in starts:
            if args.max_samples > 0 and count >= args.max_samples:
                return count
            if args.max_samples_per_dataset > 0 and dataset_count >= args.max_samples_per_dataset:
                return count

            requested_frame_indices = [start_step + i * args.frame_stride for i in range(args.num_frames)]
            last_valid_step = max(0, num_steps - 1)
            frame_indices = [min(idx, last_valid_step) for idx in requested_frame_indices]
            try:
                camera_frames = [read_frames(video_path, frame_indices) for video_path in video_paths]
            except Exception as exc:
                print(f"[skip] Failed reading camera videos {video_paths} frames {frame_indices}: {exc}")
                continue

            if args.camera_size is not None:
                camera_height, camera_width = int(args.camera_size[0]), int(args.camera_size[1])
                camera_frames = [
                    [resize_frame(frame, camera_height, camera_width) for frame in frames]
                    for frames in camera_frames
                ]

            frames = concat_camera_frames(camera_frames, args.concat_multi_camera)
            height, width = frames[0].shape[:2]
            primary_height, primary_width = camera_frames[0][0].shape[:2]
            masks = make_primary_camera_mask(
                record=record,
                frame_indices=frame_indices,
                primary_height=primary_height,
                primary_width=primary_width,
                output_height=height,
                output_width=width,
                pad_px=args.bbox_pad_px,
                bbox_scale=args.bbox_scale,
                bbox_format=args.bbox_format,
            )
            if masks.sum() == 0:
                print(f"[skip] Empty mask for {dataset_name} episode {record.get('episode_index')} step {start_step}")
                continue

            sample_id = f"{dataset_name}_ep{episode_index:06d}_step{start_step:06d}"
            rel_clip = Path("clips") / dataset_name / f"{sample_id}.mp4"
            rel_mask = Path("masks") / dataset_name / f"{sample_id}.npy"
            clip_path = args.output_dir / rel_clip
            mask_path = args.output_dir / rel_mask
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)

            write_video(clip_path, frames, args.fps)
            np.save(mask_path, masks)

            if args.write_overlays:
                rel_overlay = Path("overlays") / dataset_name / f"{sample_id}.mp4"
                write_overlay(args.output_dir / rel_overlay, frames, masks, args.fps)

            manifest = {
                "id": sample_id,
                "video_path": str(rel_clip),
                "roi_mask_path": str(rel_mask),
                "source_video_path": str(video_paths[0]),
                "source_video_paths": [str(video_path) for video_path in video_paths],
                "caption": get_episode_instruction(dataset_dir, record),
                "dataset_name": dataset_name,
                "episode_index": episode_index,
                "start_step": int(start_step),
                "frame_indices": frame_indices,
                "requested_frame_indices": requested_frame_indices,
                "camera_key": primary_camera_key,
                "camera_keys": camera_keys,
                "concat_multi_camera": args.concat_multi_camera if len(camera_keys) > 1 else "none",
                "per_camera_height": int(primary_height),
                "per_camera_width": int(primary_width),
                "width": int(width),
                "height": int(height),
                "num_frames": int(args.num_frames),
                "frame_stride": int(args.frame_stride),
                "fps": float(args.fps),
                "bbox_format": args.bbox_format,
                "bbox_scale": float(args.bbox_scale),
                "bbox_pad_px": int(args.bbox_pad_px),
                "roi_mask_sum": int(masks.sum()),
                "is_padded": frame_indices != requested_frame_indices,
                "padded_frame_count": int(sum(a != b for a, b in zip(frame_indices, requested_frame_indices))),
            }
            manifest_f.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            csv_writer.writerow(csv_row_from_manifest(manifest, args.output_dir, args.path_mode))
            count += 1
            dataset_count += 1

    return count


def main() -> None:
    args = parse_args()
    if (args.num_frames - 1) % 4 != 0:
        raise ValueError(f"--num-frames must satisfy 4k+1 for Wan, got {args.num_frames}")

    args.samples_per_episode_by_dataset_map = parse_dataset_int_map(args.samples_per_episode_by_dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    csv_path = args.output_dir / "train.csv"
    csv_fieldnames = [
        "id",
        "text",
        "path",
        "video_path",
        "mask_path",
        "num_frames",
        "width",
        "height",
        "fps",
        "dataset_name",
        "episode_index",
        "start_step",
        "frame_stride",
        "frame_indices_json",
        "camera_key",
        "source_video_path",
        "camera_keys_json",
        "source_video_paths_json",
        "concat_multi_camera",
        "roi_mask_sum",
    ]

    count = 0
    with manifest_path.open("w", encoding="utf-8") as manifest_f, csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as csv_f:
        csv_writer = csv.DictWriter(csv_f, fieldnames=csv_fieldnames)
        csv_writer.writeheader()
        for dataset_name in args.datasets:
            count = export_dataset(args, dataset_name, manifest_f, csv_writer, count)
            if args.max_samples > 0 and count >= args.max_samples:
                break

    print(f"Exported {count} samples to {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Train CSV: {csv_path}")


if __name__ == "__main__":
    main()
