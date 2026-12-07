#!/usr/bin/env python3
"""Export DIDO object/gripper V2 clips with episode-level parallelism."""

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
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_DATA_ROOT = None
DEFAULT_OUTPUT_DIR = Path("data/libero_2cam224_33f_stride1_objectgripper_v2")
DEFAULT_SUITES = (
    "libero_spatial_no_noops_lerobot",
    "libero_goal_no_noops_lerobot",
    "libero_object_no_noops_lerobot",
    "libero_10_no_noops_lerobot",
)
OBJECT_FILE = "episode_sam3_bboxes_from_dino_final.jsonl"
GRIPPER_FILE = "episode_gripper_state_bboxes_final.jsonl"
HEAD_CAMERA = "observation.images.image"
WRIST_CAMERA = "observation.images.wrist_image"


@dataclass(frozen=True)
class EpisodeTask:
    suite: str
    episode_index: int
    task_index: int | None
    num_steps: int
    task_language: str
    starts: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES))
    parser.add_argument("--num-frames", type=int, default=33)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--sample-step-stride", type=int, default=32)
    parser.add_argument("--task-indices", type=int, nargs="+", default=None)
    parser.add_argument("--prompt-style", choices=("raw", "dido_template", "fastwam_template"), default="raw",
                        help="Use raw task text or the DIDO instruction template (legacy alias: fastwam_template)")
    parser.add_argument("--camera-size", type=int, nargs=2, default=[224, 224], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def format_prompt(task_language: str, prompt_style: str) -> str:
    task_language = str(task_language).strip()
    if prompt_style == "raw":
        return task_language
    if prompt_style in ("dido_template", "fastwam_template"):
        prefix = "A video recorded from a robot's point of view executing the following instruction: "
        if task_language.startswith(prefix):
            return task_language
        return f"{prefix}{task_language}"
    raise ValueError(f"Unsupported prompt_style={prompt_style!r}")


def resolve_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    raise FileNotFoundError("ffmpeg not found on PATH")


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


def load_episode_index(path: Path) -> dict[int, dict[str, Any]]:
    return {int(record["episode_index"]): record for record in iter_jsonl(path)}


def video_path(dataset_dir: Path, camera_key: str, episode_index: int) -> Path:
    return dataset_dir / "videos" / "chunk-000" / camera_key / f"episode_{episode_index:06d}.mp4"


def dense_boxes(record: dict[str, Any], key: str = "active_bbox") -> list[Any]:
    dense = record.get("dense_labels", {})
    boxes = dense.get(key) if isinstance(dense, dict) else None
    if isinstance(boxes, list):
        return boxes
    boxes = dense.get("active_bbox") if isinstance(dense, dict) else None
    if isinstance(boxes, list):
        return boxes
    raise ValueError(f"Missing dense bbox track for episode {record.get('episode_index')}")


def episode_steps(record: dict[str, Any]) -> int:
    for key in ("num_steps", "episode_length"):
        if record.get(key) is not None:
            return int(record[key])
    return len(dense_boxes(record))


def make_start_steps(num_steps: int, num_frames: int, frame_stride: int, sample_step_stride: int) -> list[int]:
    last_offset = (num_frames - 1) * frame_stride
    max_start = num_steps - 1 - last_offset
    if max_start < 0:
        return []
    return list(range(0, max_start + 1, sample_step_stride))


def build_tasks(args: argparse.Namespace) -> list[EpisodeTask]:
    tasks: list[EpisodeTask] = []
    task_indices = set(args.task_indices) if args.task_indices is not None else None
    for suite in args.suites:
        annotation_dir = args.data_root / suite / "annotations"
        object_index = load_episode_index(annotation_dir / OBJECT_FILE)
        gripper_index = load_episode_index(annotation_dir / GRIPPER_FILE)
        dataset_dir = args.data_root / suite
        for episode_index in sorted(set(object_index) & set(gripper_index)):
            object_record = object_index[episode_index]
            task_index = object_record.get("task_index")
            task_index = int(task_index) if task_index is not None else None
            if task_indices is not None and task_index not in task_indices:
                continue
            head_video = video_path(dataset_dir, HEAD_CAMERA, episode_index)
            wrist_video = video_path(dataset_dir, WRIST_CAMERA, episode_index)
            if not head_video.exists() or not wrist_video.exists():
                continue
            num_steps = min(episode_steps(object_record), episode_steps(gripper_index[episode_index]))
            starts = make_start_steps(num_steps, args.num_frames, args.frame_stride, args.sample_step_stride)
            if not starts:
                continue
            tasks.append(
                EpisodeTask(
                    suite=suite,
                    episode_index=episode_index,
                    task_index=task_index,
                    num_steps=num_steps,
                    task_language=format_prompt(str(object_record.get("task_language") or ""), args.prompt_style),
                    starts=starts,
                )
            )
    return tasks


def extract_video_frames(video: Path, frame_dir: Path) -> None:
    frame_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_ffmpeg(),
        "-y",
        "-i",
        str(video),
        "-q:v",
        "2",
        "-start_number",
        "0",
        str(frame_dir / "raw_%06d.jpg"),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def write_video_from_pngs(frame_dir: Path, output_path: Path, fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_ffmpeg(),
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def resize_frame(path: Path, camera_size: list[int]) -> Image.Image:
    height, width = int(camera_size[0]), int(camera_size[1])
    image = Image.open(path).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    return image


def render_episode_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    suite = task["suite"]
    episode_index = int(task["episode_index"])
    starts = [int(value) for value in task["starts"]]
    frame_stride = int(task["frame_stride"])
    num_frames = int(task["num_frames"])
    fps = float(task["fps"])
    data_root = Path(task["data_root"])
    output_dir = Path(task["output_dir"])
    camera_size = [int(task["camera_size"][0]), int(task["camera_size"][1])]
    task_language = str(task.get("task_language") or "")
    dataset_dir = data_root / suite
    head_video = video_path(dataset_dir, HEAD_CAMERA, episode_index)
    wrist_video = video_path(dataset_dir, WRIST_CAMERA, episode_index)

    manifests: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="object_gripper_v2_full_") as tmp_text:
        tmp = Path(tmp_text)
        head_dir = tmp / "head_jpg"
        wrist_dir = tmp / "wrist_jpg"
        extract_video_frames(head_video, head_dir)
        extract_video_frames(wrist_video, wrist_dir)

        frame_cache: dict[int, Image.Image] = {}
        for start_step in starts:
            frame_indices = [start_step + offset * frame_stride for offset in range(num_frames)]
            sample_id = f"{suite}_ep{episode_index:06d}_step{start_step:06d}"
            rel_clip = Path("clips") / suite / f"{sample_id}.mp4"
            clip_path = output_dir / rel_clip
            clip_tmp = tmp / f"clip_{start_step:06d}"
            clip_tmp.mkdir(parents=True, exist_ok=True)

            for out_idx, frame_index in enumerate(frame_indices):
                if frame_index not in frame_cache:
                    head_path = head_dir / f"raw_{frame_index:06d}.jpg"
                    wrist_path = wrist_dir / f"raw_{frame_index:06d}.jpg"
                    if not head_path.exists() or not wrist_path.exists():
                        raise FileNotFoundError(f"Missing extracted frame {frame_index} for {suite} ep {episode_index}")
                    head = resize_frame(head_path, camera_size)
                    wrist = resize_frame(wrist_path, camera_size)
                    frame = Image.new("RGB", (head.width + wrist.width, head.height))
                    frame.paste(head, (0, 0))
                    frame.paste(wrist, (head.width, 0))
                    frame_cache[frame_index] = frame
                frame_cache[frame_index].save(clip_tmp / f"{out_idx:06d}.png")

            write_video_from_pngs(clip_tmp, clip_path, fps)
            manifests.append(
                {
                    "id": sample_id,
                    "video_path": str(clip_path.resolve()),
                    "caption": task_language,
                    "dataset_name": suite,
                    "episode_index": episode_index,
                    "start_step": int(start_step),
                    "frame_indices": frame_indices,
                    "frame_stride": frame_stride,
                    "sample_step_stride": int(task["sample_step_stride"]),
                    "source_video_paths": [str(head_video), str(wrist_video)],
                    "camera_keys": [HEAD_CAMERA, WRIST_CAMERA],
                    "concat_multi_camera": "horizontal",
                    "width": 448,
                    "height": 224,
                    "num_frames": num_frames,
                    "fps": fps,
                }
            )
    return manifests


def csv_row(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": manifest["id"],
        "text": manifest["caption"],
        "path": manifest["video_path"],
        "video_path": manifest["video_path"],
        "num_frames": manifest["num_frames"],
        "width": manifest["width"],
        "height": manifest["height"],
        "fps": manifest["fps"],
        "dataset_name": manifest["dataset_name"],
        "episode_index": manifest["episode_index"],
        "start_step": manifest["start_step"],
        "frame_stride": manifest["frame_stride"],
        "frame_indices_json": json.dumps(manifest["frame_indices"]),
        "camera_key": HEAD_CAMERA,
        "camera_keys_json": json.dumps(manifest["camera_keys"]),
        "source_video_paths_json": json.dumps(manifest["source_video_paths"]),
        "concat_multi_camera": manifest["concat_multi_camera"],
    }


def prepare_output(output_dir: Path, force: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        return
    for name in ("clips",):
        path = output_dir / name
        if path.exists():
            shutil.rmtree(path)
    for name in ("train.csv", "manifest.jsonl", "summary.json"):
        path = output_dir / name
        if path.exists():
            path.unlink()


def main() -> None:
    args = parse_args()
    prepare_output(args.output_dir, args.force)
    tasks = build_tasks(args)
    expected_clips = sum(len(task.starts) for task in tasks)
    print(
        f"Exporting {expected_clips} clips from {len(tasks)} episodes "
        f"with workers={args.workers}, sample_step_stride={args.sample_step_stride}",
        flush=True,
    )

    worker_tasks = [
        {
            "suite": task.suite,
            "episode_index": task.episode_index,
            "task_index": task.task_index,
            "starts": task.starts,
            "task_language": task.task_language,
            "data_root": str(args.data_root),
            "output_dir": str(args.output_dir),
            "num_frames": int(args.num_frames),
            "frame_stride": int(args.frame_stride),
            "sample_step_stride": int(args.sample_step_stride),
            "camera_size": [int(args.camera_size[0]), int(args.camera_size[1])],
            "fps": float(args.fps),
        }
        for task in tasks
    ]

    manifests: list[dict[str, Any]] = []
    completed_episodes = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {executor.submit(render_episode_task, task): task for task in worker_tasks}
        for future in as_completed(futures):
            task = futures[future]
            episode_manifests = future.result()
            manifests.extend(episode_manifests)
            completed_episodes += 1
            if completed_episodes % 50 == 0 or completed_episodes == len(worker_tasks):
                print(
                    f"completed_episodes={completed_episodes}/{len(worker_tasks)} "
                    f"clips={len(manifests)}/{expected_clips}",
                    flush=True,
                )

    manifests.sort(key=lambda item: (item["dataset_name"], int(item["episode_index"]), int(item["start_step"])))
    manifest_path = args.output_dir / "manifest.jsonl"
    csv_path = args.output_dir / "train.csv"
    fieldnames = [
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
    with manifest_path.open("w", encoding="utf-8") as manifest_f, csv_path.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()
        for manifest in manifests:
            manifest_f.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            writer.writerow(csv_row(manifest))

    by_suite: dict[str, int] = {}
    for manifest in manifests:
        by_suite[manifest["dataset_name"]] = by_suite.get(manifest["dataset_name"], 0) + 1
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "data_root": str(args.data_root),
                "output_dir": str(args.output_dir),
                "num_episodes": len(tasks),
                "num_clips": len(manifests),
                "clips_by_suite": by_suite,
                "num_frames": int(args.num_frames),
                "frame_stride": int(args.frame_stride),
                "sample_step_stride": int(args.sample_step_stride),
                "task_indices": list(args.task_indices) if args.task_indices is not None else None,
                "prompt_style": str(args.prompt_style),
                "camera_size": [int(args.camera_size[0]), int(args.camera_size[1])],
                "fps": float(args.fps),
                "workers": int(args.workers),
                "manifest": str(manifest_path),
                "train_csv": str(csv_path),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(manifests)} clips to {args.output_dir}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)
    print(f"Train CSV: {csv_path}", flush=True)
    print(f"Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
