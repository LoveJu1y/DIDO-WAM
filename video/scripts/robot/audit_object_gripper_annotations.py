#!/usr/bin/env python3
"""Audit dense object/gripper bbox annotations for Turbo object-aware V2."""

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
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_DATA_ROOT = None
DEFAULT_OUTPUT_JSON = Path("data/libero_2cam224_33f_stride1_objectgripper_v2/audits/annotation_audit.json")
DEFAULT_SUITES = (
    "libero_spatial_no_noops_lerobot",
    "libero_goal_no_noops_lerobot",
    "libero_object_no_noops_lerobot",
    "libero_10_no_noops_lerobot",
)
OBJECT_FILE = "episode_sam3_bboxes_from_dino_final.jsonl"
GRIPPER_FILE = "episode_gripper_state_bboxes_final.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES))
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--max-examples", type=int, default=8)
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


def load_episode_index(path: Path) -> dict[int, dict[str, Any]]:
    index: dict[int, dict[str, Any]] = {}
    for record in iter_jsonl(path):
        episode_index = int(record["episode_index"])
        if episode_index in index:
            raise ValueError(f"Duplicate episode_index={episode_index} in {path}")
        index[episode_index] = record
    return index


def dense_boxes(record: dict[str, Any], preferred_key: str) -> tuple[str, list[Any]]:
    dense = record.get("dense_labels")
    if not isinstance(dense, dict):
        return "", []
    boxes = dense.get(preferred_key)
    if isinstance(boxes, list):
        return preferred_key, boxes
    boxes = dense.get("active_bbox")
    if isinstance(boxes, list):
        return "active_bbox", boxes
    return "", []


def expected_steps(record: dict[str, Any], boxes: list[Any]) -> int:
    for key in ("num_steps", "episode_length"):
        value = record.get(key)
        if value is not None:
            return int(value)
    return len(boxes)


def confidence_at(record: dict[str, Any], index: int) -> float | None:
    scores = record.get("dense_scores")
    if isinstance(scores, list) and index < len(scores):
        value = scores[index]
        return None if value is None else float(value)
    step_bboxes = record.get("step_bboxes")
    if isinstance(step_bboxes, list) and index < len(step_bboxes):
        value = step_bboxes[index].get("confidence")
        return None if value is None else float(value)
    return None


def annotation_valid_at(record: dict[str, Any], index: int) -> bool | None:
    valid_steps = record.get("valid_steps")
    if isinstance(valid_steps, list) and index < len(valid_steps):
        return bool(valid_steps[index])
    return None


def bbox_flags(box: Any) -> dict[str, bool]:
    present = isinstance(box, list) and len(box) == 4
    finite = present and all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in box)
    in_bounds = finite and min(float(value) for value in box) >= 0.0 and max(float(value) for value in box) <= 1.0
    positive_area = finite and float(box[2]) > float(box[0]) and float(box[3]) > float(box[1])
    return {
        "present": bool(present),
        "finite": bool(finite),
        "in_bounds": bool(in_bounds),
        "positive_area": bool(positive_area),
        "supervisable": bool(present and finite and in_bounds),
    }


def add_example(examples: list[dict[str, Any]], max_examples: int, item: dict[str, Any]) -> None:
    if len(examples) < max_examples:
        examples.append(item)


def audit_track(
    record: dict[str, Any],
    *,
    preferred_key: str,
    max_examples: int,
) -> dict[str, Any]:
    bbox_key, boxes = dense_boxes(record, preferred_key)
    counters: Counter[str] = Counter()
    confidence_hist: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {
        "missing_or_malformed_bbox": [],
        "out_of_bounds_bbox": [],
        "degenerate_bbox": [],
        "annotation_invalid": [],
        "zero_confidence": [],
    }

    expected = expected_steps(record, boxes)
    counters["episodes"] = 1
    counters["expected_steps"] = expected
    counters["track_length"] = len(boxes)
    if not bbox_key:
        counters["missing_dense_track"] = 1
    if len(boxes) != expected:
        counters["length_mismatch"] = 1

    for step in range(min(len(boxes), expected)):
        box = boxes[step]
        flags = bbox_flags(box)
        counters["steps"] += 1
        for key, value in flags.items():
            if value:
                counters[f"{key}_steps"] += 1
        if not flags["present"] or not flags["finite"]:
            add_example(
                examples["missing_or_malformed_bbox"],
                max_examples,
                {"episode_index": record["episode_index"], "step": step, "bbox": box},
            )
        elif not flags["in_bounds"]:
            add_example(
                examples["out_of_bounds_bbox"],
                max_examples,
                {"episode_index": record["episode_index"], "step": step, "bbox": box},
            )
        elif not flags["positive_area"]:
            add_example(
                examples["degenerate_bbox"],
                max_examples,
                {"episode_index": record["episode_index"], "step": step, "bbox": box},
            )

        valid = annotation_valid_at(record, step)
        if valid is False:
            counters["annotation_invalid_steps"] += 1
            add_example(
                examples["annotation_invalid"],
                max_examples,
                {"episode_index": record["episode_index"], "step": step, "bbox": box},
            )
        elif valid is True:
            counters["annotation_valid_steps"] += 1

        confidence = confidence_at(record, step)
        if confidence is None:
            counters["missing_confidence_steps"] += 1
        else:
            if confidence <= 0.0:
                counters["zero_confidence_steps"] += 1
                add_example(
                    examples["zero_confidence"],
                    max_examples,
                    {"episode_index": record["episode_index"], "step": step, "bbox": box},
                )
            confidence_hist[confidence_bucket(confidence)] += 1

    return {
        "bbox_key": bbox_key,
        "bbox_target": record.get("bbox_target"),
        "bbox_format": record.get("bbox_format"),
        "camera_key": record.get("camera_key"),
        "counters": dict(counters),
        "confidence_histogram": dict(sorted(confidence_hist.items())),
        "examples": examples,
    }


def confidence_bucket(value: float) -> str:
    if value <= 0.0:
        return "0"
    if value < 0.25:
        return "(0,0.25)"
    if value < 0.5:
        return "[0.25,0.5)"
    if value < 0.75:
        return "[0.5,0.75)"
    if value < 1.0:
        return "[0.75,1)"
    return "1"


def merge_track_summary(total: dict[str, Any], item: dict[str, Any], max_examples: int) -> None:
    if "bbox_key" not in total:
        total["bbox_key"] = item["bbox_key"]
        total["bbox_target_values"] = Counter()
        total["bbox_format_values"] = Counter()
        total["camera_key_values"] = Counter()
        total["counters"] = Counter()
        total["confidence_histogram"] = Counter()
        total["examples"] = {key: [] for key in item["examples"]}

    total["bbox_target_values"][str(item.get("bbox_target"))] += 1
    total["bbox_format_values"][str(item.get("bbox_format"))] += 1
    total["camera_key_values"][str(item.get("camera_key"))] += 1
    total["counters"].update(item["counters"])
    total["confidence_histogram"].update(item["confidence_histogram"])
    for key, values in item["examples"].items():
        for value in values:
            add_example(total["examples"][key], max_examples, value)


def finalize_track_summary(total: dict[str, Any]) -> dict[str, Any]:
    result = dict(total)
    result["bbox_target_values"] = dict(total["bbox_target_values"])
    result["bbox_format_values"] = dict(total["bbox_format_values"])
    result["camera_key_values"] = dict(total["camera_key_values"])
    result["counters"] = dict(total["counters"])
    result["confidence_histogram"] = dict(sorted(total["confidence_histogram"].items()))
    return result


def audit_suite(data_root: Path, suite: str, max_examples: int) -> dict[str, Any]:
    annotation_dir = data_root / suite / "annotations"
    object_path = annotation_dir / OBJECT_FILE
    gripper_path = annotation_dir / GRIPPER_FILE
    if not object_path.exists():
        raise FileNotFoundError(f"Missing object annotation file: {object_path}")
    if not gripper_path.exists():
        raise FileNotFoundError(f"Missing gripper annotation file: {gripper_path}")

    object_index = load_episode_index(object_path)
    gripper_index = load_episode_index(gripper_path)
    object_episodes = set(object_index)
    gripper_episodes = set(gripper_index)
    common_episodes = sorted(object_episodes & gripper_episodes)

    object_total: dict[str, Any] = {}
    gripper_total: dict[str, Any] = {}
    episode_mismatches = []
    long_metadata = Counter()

    for episode_index in common_episodes:
        object_record = object_index[episode_index]
        gripper_record = gripper_index[episode_index]
        object_summary = audit_track(object_record, preferred_key="active_bbox", max_examples=max_examples)
        gripper_summary = audit_track(gripper_record, preferred_key="gripper_bbox", max_examples=max_examples)
        merge_track_summary(object_total, object_summary, max_examples)
        merge_track_summary(gripper_total, gripper_summary, max_examples)

        object_boxes = dense_boxes(object_record, "active_bbox")[1]
        gripper_boxes = dense_boxes(gripper_record, "gripper_bbox")[1]
        if len(object_boxes) != len(gripper_boxes):
            add_example(
                episode_mismatches,
                max_examples,
                {
                    "episode_index": episode_index,
                    "object_len": len(object_boxes),
                    "gripper_len": len(gripper_boxes),
                },
            )
        if suite.startswith("libero_10"):
            dense = object_record.get("dense_labels", {})
            if isinstance(dense.get("active_target"), list):
                long_metadata["active_target_tracks"] += 1
            if isinstance(object_record.get("selection"), dict):
                long_metadata["selection_records"] += 1
            if isinstance(object_record.get("stage_target_bboxes"), dict):
                long_metadata["stage_target_bboxes_records"] += 1
            fill_flags = object_record.get("dense_bbox_filled")
            if isinstance(fill_flags, list):
                long_metadata["filled_object_frames"] += sum(1 for value in fill_flags if value)

    return {
        "suite": suite,
        "annotation_dir": str(annotation_dir),
        "object_file": str(object_path),
        "gripper_file": str(gripper_path),
        "episode_counts": {
            "object": len(object_index),
            "gripper": len(gripper_index),
            "common": len(common_episodes),
            "object_only": len(object_episodes - gripper_episodes),
            "gripper_only": len(gripper_episodes - object_episodes),
        },
        "object_only_examples": sorted(object_episodes - gripper_episodes)[:max_examples],
        "gripper_only_examples": sorted(gripper_episodes - object_episodes)[:max_examples],
        "episode_length_mismatch_examples": episode_mismatches,
        "object_track": finalize_track_summary(object_total),
        "gripper_track": finalize_track_summary(gripper_total),
        "long_metadata": dict(long_metadata),
    }


def main() -> None:
    args = parse_args()
    results = {
        "data_root": str(args.data_root),
        "object_file": OBJECT_FILE,
        "gripper_file": GRIPPER_FILE,
        "suites": [],
    }
    for suite in args.suites:
        results["suites"].append(audit_suite(args.data_root, suite, args.max_examples))

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote audit: {args.output_json}")
    for suite_result in results["suites"]:
        counts = suite_result["episode_counts"]
        obj = suite_result["object_track"]["counters"]
        grip = suite_result["gripper_track"]["counters"]
        print(
            f"{suite_result['suite']}: episodes common={counts['common']} "
            f"object_steps={obj.get('steps', 0)} object_supervisable={obj.get('supervisable_steps', 0)} "
            f"gripper_steps={grip.get('steps', 0)} gripper_supervisable={grip.get('supervisable_steps', 0)} "
            f"gripper_degenerate={grip.get('steps', 0) - grip.get('positive_area_steps', 0)}"
        )


if __name__ == "__main__":
    main()
