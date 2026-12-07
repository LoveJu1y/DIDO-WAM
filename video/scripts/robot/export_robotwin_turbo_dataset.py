#!/usr/bin/env python3
"""Export RoboTwin clips into the DIDO video training format.

The RoboTwin camera layout uses three views:

- cam_high: 320x256 on top
- cam_left_wrist: 160x128 bottom-left
- cam_right_wrist: 160x128 bottom-right
- final frame: 320x384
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
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import imageio
import numpy as np
from PIL import Image


DEFAULT_DATA_ROOT = None
CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=33)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--sample-step-stride", type=int, default=32)
    parser.add_argument("--samples-per-episode", type=int, default=0, help="Use <=0 for all start steps.")
    parser.add_argument("--max-samples", type=int, default=0, help="Use <=0 for all samples.")
    parser.add_argument("--episode-indices", type=int, nargs="+", default=None)
    parser.add_argument("--start-steps", type=int, nargs="+", default=None)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--path-mode", choices=("absolute", "relative"), default="absolute")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=0,
        help="Maximum submitted-but-not-yet-collected worker jobs. Use <=0 for workers*4.",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Reuse already written clip files.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.num_frames - 1) % 4 != 0:
        raise ValueError(f"--num-frames must satisfy 4k+1 for Wan, got {args.num_frames}")
    if args.frame_stride <= 0:
        raise ValueError("--frame-stride must be positive")
    if args.sample_step_stride <= 0:
        raise ValueError("--sample-step-stride must be positive")
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.max_inflight < 0:
        raise ValueError("--max-inflight must be non-negative")
    return args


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


def load_episode_summaries(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for record in iter_jsonl(path):
        episode_index = int(record["episode_index"])
        if episode_index in records:
            raise ValueError(f"Duplicate episode_index={episode_index} in {path}")
        records[episode_index] = {
            "num_steps": int(record.get("num_steps", 0)),
            "task_language": record.get("task_language", ""),
        }
    return records


def load_episode_tasks(path: Path) -> dict[int, str]:
    tasks: dict[int, str] = {}
    if not path.exists():
        return tasks
    for record in iter_jsonl(path):
        episode_index = int(record["episode_index"])
        raw_tasks = record.get("tasks")
        if isinstance(raw_tasks, list) and raw_tasks and isinstance(raw_tasks[0], str):
            tasks[episode_index] = raw_tasks[0]
    return tasks


def episode_chunk(episode_index: int, chunk_size: int) -> int:
    return episode_index // chunk_size


def video_path(data_root: Path, episode_index: int, camera_key: str, chunk_size: int) -> Path:
    chunk = episode_chunk(episode_index, chunk_size)
    return data_root / "videos" / f"chunk-{chunk:03d}" / camera_key / f"episode_{episode_index:06d}.mp4"


def read_frames(path: Path, frame_indices: list[int]) -> list[np.ndarray]:
    with imageio.get_reader(path) as reader:
        return [np.asarray(reader.get_data(idx), dtype=np.uint8) for idx in frame_indices]


def resize_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[:2] == (height, width):
        return frame
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


def compose_robotwin_frame(high: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    high = resize_frame(high, 256, 320)
    left = resize_frame(left, 128, 160)
    right = resize_frame(right, 128, 160)
    bottom = np.concatenate([left, right], axis=1)
    return np.concatenate([high, bottom], axis=0)


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}{path.suffix}")
    try:
        imageio.mimsave(tmp_path, frames, fps=fps, format="FFMPEG", codec="libx264")
    except Exception:
        imageio.mimsave(tmp_path, frames, fps=fps, codec="mpeg4")
    tmp_path.replace(path)


def export_one_sample(job: dict[str, Any]) -> tuple[int, dict[str, Any] | None, str | None]:
    paths = [Path(path) for path in job["source_video_paths"]]
    clip_path = Path(job["clip_path"])
    frame_indices = [int(value) for value in job["frame_indices"]]
    try:
        if not (bool(job.get("skip_existing", False)) and clip_path.exists()):
            camera_frames = [read_frames(path, frame_indices) for path in paths]
            frames = [
                compose_robotwin_frame(high, left, right)
                for high, left, right in zip(camera_frames[0], camera_frames[1], camera_frames[2])
            ]
            write_video(clip_path, frames, float(job["fps"]))
    except Exception as exc:
        tmp_path = clip_path.with_name(f"{clip_path.stem}.tmp.{os.getpid()}{clip_path.suffix}")
        if tmp_path.exists():
            tmp_path.unlink()
        return int(job["job_index"]), None, str(exc)

    manifest = {
        "id": job["sample_id"],
        "video_path": job["rel_clip"],
        "caption": job["caption"],
        "dataset_name": job["dataset_name"],
        "episode_index": int(job["episode_index"]),
        "start_step": int(job["start_step"]),
        "frame_indices": frame_indices,
        "requested_frame_indices": [int(value) for value in job["requested_frame_indices"]],
        "frame_stride": int(job["frame_stride"]),
        "source_video_paths": job["source_video_paths"],
        "camera_key": CAMERA_KEYS[0],
        "camera_keys": list(CAMERA_KEYS),
        "concat_multi_camera": "robotwin_top_wrist_bottom",
        "width": 320,
        "height": 384,
        "num_frames": int(job["num_frames"]),
        "fps": float(job["fps"]),
        "is_padded": bool(job["is_padded"]),
        "padded_frame_count": int(job["padded_frame_count"]),
    }
    return int(job["job_index"]), manifest, None


def maybe_relpath(path: Path, output_dir: Path, path_mode: str) -> str:
    if path_mode == "relative":
        return str(path.relative_to(output_dir))
    return str(path.resolve())


def make_start_steps(num_steps: int, num_frames: int, frame_stride: int, sample_step_stride: int) -> list[int]:
    if num_steps <= 0:
        return []
    last_offset = (num_frames - 1) * frame_stride
    max_start = max(0, num_steps - 1 - last_offset)
    return list(range(0, max_start + 1, sample_step_stride))


def csv_row_from_manifest(manifest: dict[str, Any], output_dir: Path, path_mode: str) -> dict[str, Any]:
    clip_path = output_dir / manifest["video_path"]
    return {
        "id": manifest["id"],
        "text": manifest["caption"],
        "path": maybe_relpath(clip_path, output_dir, path_mode),
        "video_path": maybe_relpath(clip_path, output_dir, path_mode),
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
        "camera_keys_json": json.dumps(manifest["camera_keys"]),
        "source_video_paths_json": json.dumps(manifest["source_video_paths"]),
        "concat_multi_camera": manifest["concat_multi_camera"],
    }


def main() -> None:
    args = parse_args()
    info_path = args.data_root / "meta" / "info.json"
    object_path = args.data_root / "annotations" / "episode_sam3_bboxes_from_dino_final.jsonl"
    gripper_path = args.data_root / "annotations" / "episode_gripper_state_bboxes_final.jsonl"
    if not info_path.exists():
        raise FileNotFoundError(info_path)
    if not object_path.exists() or not gripper_path.exists():
        raise FileNotFoundError(f"Missing object/gripper annotations under {args.data_root / 'annotations'}")

    with info_path.open("r", encoding="utf-8") as f:
        info = json.load(f)
    chunk_size = int(info.get("chunks_size", 1000))
    dataset_name = args.data_root.name

    object_records = load_episode_summaries(object_path)
    gripper_records = load_episode_summaries(gripper_path)
    episode_tasks = load_episode_tasks(args.data_root / "meta" / "episodes.jsonl")
    episode_indices = sorted(set(object_records) & set(gripper_records))
    if args.episode_indices is not None:
        wanted = set(args.episode_indices)
        episode_indices = [idx for idx in episode_indices if idx in wanted]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    csv_path = args.output_dir / "train.csv"
    if not args.overwrite and (manifest_path.exists() or csv_path.exists()):
        raise FileExistsError(f"{args.output_dir} already contains manifest/train.csv; pass --overwrite")

    csv_fieldnames = [
        "id",
        "text",
        "path",
        "video_path",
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
        "camera_keys_json",
        "source_video_paths_json",
        "concat_multi_camera",
    ]

    jobs: list[dict[str, Any]] = []
    count = 0
    skipped_missing_videos = 0
    for episode_index in episode_indices:
        if args.max_samples > 0 and count >= args.max_samples:
            break
        record = object_records[episode_index]
        num_steps = min(int(record.get("num_steps", 0)), int(gripper_records[episode_index].get("num_steps", 0)))
        starts = make_start_steps(num_steps, args.num_frames, args.frame_stride, args.sample_step_stride)
        if args.start_steps is not None:
            wanted_starts = set(args.start_steps)
            starts = [start for start in starts if start in wanted_starts]
        if args.samples_per_episode > 0:
            starts = starts[: args.samples_per_episode]
        if not starts:
            continue

        paths = [video_path(args.data_root, episode_index, key, chunk_size) for key in CAMERA_KEYS]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            skipped_missing_videos += 1
            print(f"[skip] episode={episode_index} missing videos: {missing}")
            continue

        caption = record.get("task_language") or episode_tasks.get(episode_index, "")
        last_valid_step = max(0, num_steps - 1)
        for start_step in starts:
            if args.max_samples > 0 and count >= args.max_samples:
                break
            requested = [start_step + i * args.frame_stride for i in range(args.num_frames)]
            frame_indices = [min(idx, last_valid_step) for idx in requested]
            sample_id = f"{dataset_name}_ep{episode_index:06d}_step{start_step:06d}"
            rel_clip = Path("clips") / dataset_name / f"{sample_id}.mp4"
            jobs.append(
                {
                    "job_index": len(jobs),
                    "sample_id": sample_id,
                    "clip_path": str(args.output_dir / rel_clip),
                    "rel_clip": str(rel_clip),
                    "caption": caption,
                    "dataset_name": dataset_name,
                    "episode_index": int(episode_index),
                    "start_step": int(start_step),
                    "frame_indices": frame_indices,
                    "requested_frame_indices": requested,
                    "frame_stride": int(args.frame_stride),
                    "source_video_paths": [str(path) for path in paths],
                    "num_frames": int(args.num_frames),
                    "fps": float(args.fps),
                    "skip_existing": bool(args.skip_existing),
                    "is_padded": frame_indices != requested,
                    "padded_frame_count": int(sum(a != b for a, b in zip(frame_indices, requested))),
                }
            )
            count += 1

    manifests_by_index: dict[int, dict[str, Any]] = {}
    failed_jobs: list[dict[str, Any]] = []
    if jobs:
        if args.workers == 1:
            for job in jobs:
                job_index, manifest, error = export_one_sample(job)
                if error is not None:
                    failed_jobs.append({"job_index": job_index, "error": error, "sample_id": job["sample_id"]})
                    print(f"[skip] {job['sample_id']} failed: {error}")
                    continue
                manifests_by_index[job_index] = manifest
                if len(manifests_by_index) % 100 == 0:
                    print(f"[progress] exported {len(manifests_by_index)}/{len(jobs)}", flush=True)
        else:
            max_inflight = int(args.max_inflight) if args.max_inflight > 0 else int(args.workers) * 4
            max_inflight = max(1, max_inflight)
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                next_job_index = 0
                completed = 0
                pending = set()
                while next_job_index < len(jobs) and len(pending) < max_inflight:
                    pending.add(executor.submit(export_one_sample, jobs[next_job_index]))
                    next_job_index += 1

                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        completed += 1
                        job_index, manifest, error = future.result()
                        if error is not None:
                            failed_jobs.append(
                                {
                                    "job_index": job_index,
                                    "error": error,
                                    "sample_id": jobs[job_index]["sample_id"],
                                }
                            )
                            print(f"[skip] {jobs[job_index]['sample_id']} failed: {error}")
                        else:
                            manifests_by_index[job_index] = manifest
                        if completed % 100 == 0 or completed == len(jobs):
                            print(f"[progress] completed {completed}/{len(jobs)}", flush=True)
                    while next_job_index < len(jobs) and len(pending) < max_inflight:
                        pending.add(executor.submit(export_one_sample, jobs[next_job_index]))
                        next_job_index += 1

    with manifest_path.open("w", encoding="utf-8") as manifest_f, csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=csv_fieldnames)
        writer.writeheader()
        for job_index in range(len(jobs)):
            manifest = manifests_by_index.get(job_index)
            if manifest is None:
                continue
            manifest_f.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            writer.writerow(csv_row_from_manifest(manifest, args.output_dir, args.path_mode))

    failed_path = args.output_dir / "failed_jobs.jsonl"
    if failed_jobs:
        with failed_path.open("w", encoding="utf-8") as f:
            for item in failed_jobs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    elif failed_path.exists():
        failed_path.unlink()

    summary = {
        "data_root": str(args.data_root),
        "output_dir": str(args.output_dir),
        "dataset_name": dataset_name,
        "num_requested_clips": len(jobs),
        "num_clips": len(manifests_by_index),
        "num_failed_clips": len(failed_jobs),
        "skipped_missing_video_episodes": skipped_missing_videos,
        "num_frames": int(args.num_frames),
        "frame_stride": int(args.frame_stride),
        "sample_step_stride": int(args.sample_step_stride),
        "height": 384,
        "width": 320,
        "camera_keys": list(CAMERA_KEYS),
        "bbox_layout_for_training": "robotwin_top_384x320",
        "workers": int(args.workers),
        "max_inflight": int(args.max_inflight) if args.max_inflight > 0 else int(args.workers) * 4,
        "skip_existing": bool(args.skip_existing),
        "train_csv": str(csv_path),
        "manifest": str(manifest_path),
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Exported {len(manifests_by_index)}/{len(jobs)} RobotWin samples to {args.output_dir}")
    print(f"Train CSV: {csv_path}")
    print("Use object_bbox_layout=robotwin_top_384x320 for training/DINO cache.")


if __name__ == "__main__":
    main()
