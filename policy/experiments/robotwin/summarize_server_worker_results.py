import argparse
import csv
import json
from pathlib import Path

import yaml


def _parse_success_rate(path: Path) -> float | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    last_value: float | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            last_value = float(stripped)
        except ValueError:
            continue
    return last_value


def _mean(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return float(sum(valid) / len(valid))


def _result_path(output_dir: Path, task: str, phase: str) -> Path:
    filename = "_result_clean.txt" if phase == "clean" else "_result_random.txt"
    phase_path = output_dir / phase / task / filename
    if phase_path.exists():
        return phase_path
    return output_dir / task / filename


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--task_file",
        required=True,
        help="External RoboTwin task_config/_eval_step_limit.yml",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    task_file = Path(args.task_file).resolve()
    with task_file.open("r", encoding="utf-8") as f:
        task_map = yaml.safe_load(f)
    tasks = list(task_map.keys())

    rows = []
    for task in tasks:
        clean = _parse_success_rate(_result_path(output_dir, task, "clean"))
        random = _parse_success_rate(_result_path(output_dir, task, "random"))
        rows.append(
            {
                "task_name": task,
                "clean_success_rate": clean,
                "random_success_rate": random,
            }
        )

    clean_mean = _mean([r["clean_success_rate"] for r in rows])
    random_mean = _mean([r["random_success_rate"] for r in rows])
    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task_name", "clean_success_rate", "random_success_rate"],
        )
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(
            {
                "task_name": "__overall__",
                "clean_success_rate": clean_mean,
                "random_success_rate": random_mean,
            }
        )
    summary_json.write_text(
        json.dumps(
            {
                "per_task": rows,
                "overall": {
                    "clean_mean_success_rate": clean_mean,
                    "random_mean_success_rate": random_mean,
                },
                "num_tasks": len(tasks),
                "num_clean_done": sum(r["clean_success_rate"] is not None for r in rows),
                "num_random_done": sum(r["random_success_rate"] is not None for r in rows),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"summary_csv={summary_csv}")
    print(f"summary_json={summary_json}")
    print(f"clean_mean={clean_mean}")
    print(f"random_mean={random_mean}")


if __name__ == "__main__":
    main()
