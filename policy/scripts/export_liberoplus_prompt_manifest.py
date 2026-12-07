#!/usr/bin/env python
"""Export LIBERO Plus task languages for text-embedding precomputation."""

import json
import sys
from pathlib import Path

from libero.libero import benchmark


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: export_liberoplus_prompt_manifest.py OUTPUT_TASKS_JSONL")

    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for suite_name in ("libero_10", "libero_goal", "libero_spatial", "libero_object"):
        suite = benchmark.get_benchmark_dict()[suite_name]()
        for task_id in range(int(suite.n_tasks)):
            rows.append({"task": str(suite.get_task(task_id).language)})

    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} task rows to {output}", flush=True)


if __name__ == "__main__":
    main()
