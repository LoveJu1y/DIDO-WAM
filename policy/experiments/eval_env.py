"""Resolve evaluation environment aliases before launching servers and workers."""

import os


def evaluation_env() -> dict[str, str]:
    env = os.environ.copy()
    for suffix in (
        "ACTION_SERVER_HOST", "ACTION_SERVER_PORT", "ACTION_SERVER_ID", "ACTION_SERVER_TIMEOUT",
        "WORKER_TASK_FILE", "WORKER_ID", "EVAL_RESUME", "VERIFY_LAST_DENOISING_CACHE",
        "ROBOTWIN_CKPT", "ROBOTWIN_OUTPUT_DIR", "ROBOTWIN_EVAL_NUM_EPISODES",
        "ROBOTWIN_INSTRUCTION_TYPE", "ROBOTWIN_REPLAN_STEPS",
    ):
        legacy = "FASTWAM_" + suffix
        if legacy in env:
            env.setdefault("DIDO_" + suffix, env[legacy])
    return env
