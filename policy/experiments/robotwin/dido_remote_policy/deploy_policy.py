import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.eval_env import evaluation_env
from experiments.robotwin.action_server_rpc import request


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    return bool(value)


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _build_robotwin_image_uint8(observation: Dict[str, Any]) -> np.ndarray:
    obs_data = observation["observation"]
    head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
    left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
    right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
    bottom = np.concatenate([left, right], axis=1)
    return np.concatenate([head, bottom], axis=0)


class RemoteRobotWinPolicy:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        timeout_s: float,
        replan_steps: int,
        timing_enabled: bool,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.replan_steps = int(max(1, replan_steps))
        self.timing_enabled = bool(timing_enabled)
        self.pending_actions: deque[np.ndarray] = deque()
        self.episode_count = 0
        self.step_count = 0
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}

    def _request_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_uint8 = _build_robotwin_image_uint8(observation)
        state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        response = request(
            self.host,
            self.port,
            {
                "cmd": "infer_action",
                "image_uint8": image_uint8,
                "state": state_vector,
                "instruction": instruction,
            },
            timeout_s=self.timeout_s,
        )
        if not response.get("ok", False):
            raise RuntimeError(
                "Remote DIDO action server failed: "
                f"{response.get('error')}\n{response.get('traceback', '')}"
            )
        return np.asarray(response["action"], dtype=np.float32)

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        action_chunk = self._request_action_chunk(observation=observation, instruction=instruction)
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError("Observation is required when the remote action queue is empty.")
            self._fill_action_queue(
                observation=observation,
                instruction=task_env.get_instruction(),
            )

        if not self.pending_actions:
            return
        action = self.pending_actions.popleft()
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def reset(self) -> None:
        self.pending_actions.clear()
        self.episode_count += 1
        self.step_count = 0
        self.reset_timing_rollout()


def get_model(usr_args: Dict[str, Any]):
    env = evaluation_env()
    host = str(usr_args.get("server_host") or env.get("DIDO_ACTION_SERVER_HOST", "127.0.0.1"))
    port_value = usr_args.get("server_port") or env.get("DIDO_ACTION_SERVER_PORT")
    if _is_none_like(port_value):
        raise ValueError("Remote DIDO policy requires server_port or DIDO_ACTION_SERVER_PORT.")
    timeout_s = float(usr_args.get("server_timeout_s") or env.get("DIDO_ACTION_SERVER_TIMEOUT", 600))

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = 8
    timing_enabled = _parse_bool(usr_args.get("timing_enabled", False))

    ping = request(host, int(port_value), {"cmd": "ping"}, timeout_s=timeout_s)
    if not ping.get("ok", False):
        raise RuntimeError(f"Remote DIDO action server ping failed: {ping}")

    return RemoteRobotWinPolicy(
        host=host,
        port=int(port_value),
        timeout_s=timeout_s,
        replan_steps=replan_steps,
        timing_enabled=timing_enabled,
    )


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    model.step(TASK_ENV, observation)


def reset_model(model):
    model.reset()
