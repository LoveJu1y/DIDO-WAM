import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.eval_env import evaluation_env


def _read_task_file(path: Path) -> list[tuple[str, str]]:
    tasks: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            task_name, phase = line.split(",", 1)
            phase = phase.strip()
            if phase not in {"clean", "random"}:
                raise ValueError(f"Unsupported RobotWin phase in task file: {phase}")
            tasks.append((task_name.strip(), phase))
    return tasks


def _phase_to_task_config(phase: str) -> str:
    if phase == "clean":
        return "demo_clean"
    if phase == "random":
        return "demo_randomized"
    raise ValueError(f"Unsupported RobotWin phase: {phase}")


def _phase_result_filename(phase: str) -> str:
    if phase == "clean":
        return "_result_clean.txt"
    if phase == "random":
        return "_result_random.txt"
    raise ValueError(f"Unsupported RobotWin phase: {phase}")


def _task_phase_output_dir(output_dir: Path, task_name: str, phase: str) -> Path:
    return output_dir / phase / task_name


def _parse_success_rate(path: Path) -> float:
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
    if last_value is None:
        raise ValueError(f"Failed to parse success rate from: {path}")
    return float(last_value)


def _is_completed(output_dir: Path, task_name: str, phase: str) -> bool:
    result_file = _task_phase_output_dir(output_dir, task_name, phase) / _phase_result_filename(phase)
    if not result_file.exists():
        return False
    try:
        _parse_success_rate(result_file)
    except Exception:
        return False
    return True


def main() -> None:
    robotwin_root = Path(os.environ["ROBOTWIN_ROOT"]).resolve()
    adapter_root = Path(__file__).resolve().parent
    adapter_config = adapter_root / "dido_remote_policy" / "deploy_policy.yml"
    if not (robotwin_root / "script" / "eval_policy.py").is_file():
        raise FileNotFoundError("ROBOTWIN_ROOT must contain script/eval_policy.py.")
    child_env = evaluation_env()
    child_env["PYTHONPATH"] = os.pathsep.join(
        [str(adapter_root), str(adapter_root.parents[1]), child_env.get("PYTHONPATH", "")]
    )
    task_file = Path(child_env["DIDO_WORKER_TASK_FILE"]).resolve()
    output_dir = Path(child_env["DIDO_ROBOTWIN_OUTPUT_DIR"]).resolve()
    ckpt_path = child_env["DIDO_ROBOTWIN_CKPT"]
    server_host = child_env.get("DIDO_ACTION_SERVER_HOST", "127.0.0.1")
    server_port = child_env["DIDO_ACTION_SERVER_PORT"]
    timeout_s = child_env.get("DIDO_ACTION_SERVER_TIMEOUT", "900")
    worker_id = child_env.get("DIDO_WORKER_ID", "worker")
    eval_num_episodes = child_env.get("DIDO_ROBOTWIN_EVAL_NUM_EPISODES", "50")
    instruction_type = child_env.get("DIDO_ROBOTWIN_INSTRUCTION_TYPE", "unseen")
    replan_steps = child_env.get("DIDO_ROBOTWIN_REPLAN_STEPS", "24")
    resume = child_env.get("DIDO_EVAL_RESUME", "1") == "1"

    tasks = _read_task_file(task_file)
    failures: list[dict[str, str | int]] = []
    completed: list[dict[str, str | float]] = []

    for task_name, phase in tasks:
        task_config = _phase_to_task_config(phase)
        task_output_dir = _task_phase_output_dir(output_dir, task_name, phase)
        result_file = task_output_dir / _phase_result_filename(phase)
        if resume and _is_completed(output_dir, task_name, phase):
            rate = _parse_success_rate(result_file)
            print(f"[robotwin-worker] skip completed {task_name}/{phase}: {rate:.4f}", flush=True)
            completed.append({"task_name": task_name, "phase": phase, "success_rate": rate})
            continue

        cmd = [
            sys.executable,
            "-B",
            "-u",
            "script/eval_policy.py",
            "--config",
            str(adapter_config),
            "--overrides",
            "--task_name",
            task_name,
            "--task_config",
            task_config,
            "--ckpt_setting",
            ckpt_path,
            "--policy_name",
            "dido_remote_policy",
            "--instruction_type",
            instruction_type,
            "--eval_num_episodes",
            str(eval_num_episodes),
            "--eval_output_dir",
            str(task_output_dir),
            "--server_host",
            server_host,
            "--server_port",
            str(server_port),
            "--server_timeout_s",
            str(timeout_s),
            "--replan_steps",
            str(replan_steps),
            "--timing_enabled",
            "False",
            "--skip_get_obs_within_replan",
            "True",
        ]
        print(f"[robotwin-worker] start {task_name}/{phase} worker={worker_id}", flush=True)
        start = time.time()
        proc = subprocess.run(cmd, cwd=str(robotwin_root), text=True, env=child_env)
        duration = time.time() - start
        if proc.returncode != 0:
            failures.append(
                {
                    "task_name": task_name,
                    "phase": phase,
                    "return_code": int(proc.returncode),
                    "reason": "eval_policy_failed",
                }
            )
            print(
                f"[robotwin-worker] failed {task_name}/{phase} rc={proc.returncode}",
                flush=True,
            )
            break

        try:
            rate = _parse_success_rate(result_file)
        except Exception as exc:
            failures.append(
                {
                    "task_name": task_name,
                    "phase": phase,
                    "return_code": 0,
                    "reason": f"result_parse_failed:{repr(exc)}",
                }
            )
            print(f"[robotwin-worker] result parse failed {task_name}/{phase}: {exc!r}", flush=True)
            break
        print(
            f"[robotwin-worker] done {task_name}/{phase} success_rate={rate:.4f} duration_s={duration:.1f}",
            flush=True,
        )
        completed.append({"task_name": task_name, "phase": phase, "success_rate": rate})

    summary = {
        "worker_id": worker_id,
        "task_file": str(task_file),
        "completed": completed,
        "failures": failures,
    }
    summary_path = output_dir / "server_worker_status" / f"worker_{worker_id}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"RobotWin worker failures: {failures}")


if __name__ == "__main__":
    main()
