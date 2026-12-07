#!/usr/bin/env python3
"""Update Turbo object/gripper V2 CSV prompts to a task-progress template."""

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


DEFAULT_CSV = Path("data/libero_2cam224_33f_stride1_objectgripper_v2_fastwamtemplate_mug_t7t8_s12/train.csv")
OLD_PREFIX = "A video recorded from a robot's point of view executing the following instruction: "
NEW_PREFIX = (
    "A video recorded from a robot's point of view. "
    "Based on the first frame, infer the current task progress and complete the full instruction: "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate the formal progress template without writing any files.")
    return parser.parse_args()


def strip_known_template(text: str) -> str:
    text = str(text).strip()
    for prefix in (NEW_PREFIX, OLD_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def main() -> None:
    args = parse_args()
    with args.csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {args.csv}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("CSV contains no training prompts.")
    if args.check_only:
        invalid = [
            index for index, row in enumerate(rows)
            if not row.get("text", "").startswith(NEW_PREFIX)
            or not row["text"][len(NEW_PREFIX):].strip()
        ]
        if invalid:
            raise ValueError(f"Expected a nonempty formal progress prompt; invalid rows: {invalid[:10]}")
        print(json.dumps({"rows": len(rows), "progress_template_valid": True}))
        return

    changed = 0
    for row in rows:
        task = strip_known_template(row.get("text", ""))
        if not task:
            raise ValueError("Cannot create a progress prompt from an empty instruction.")
        new_text = f"{NEW_PREFIX}{task}"
        if row.get("text") != new_text:
            changed += 1
        row["text"] = new_text

    if args.backup:
        backup_path = args.csv.with_suffix(args.csv.suffix + ".bak")
        backup_path.write_bytes(args.csv.read_bytes())

    with args.csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "csv": str(args.csv),
        "rows": len(rows),
        "changed_rows": changed,
        "prompt_template": NEW_PREFIX + "{task}",
    }
    summary_path = args.csv.parent / "prompt_template_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
