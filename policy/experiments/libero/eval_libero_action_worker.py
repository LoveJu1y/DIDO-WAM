import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.eval_env import evaluation_env
from experiments.libero.action_server_rpc import request
from experiments.libero.eval_libero_single import (
    LIBERO_ENV_RESOLUTION,
    NumpyEncoder,
    _denormalize_action,
    _get_num_video_frames,
    _load_cached_text_context,
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
    _resolve_dataset_stats_path,
    _validate_visualize_future_video_cfg,
    run_single_task,
)
from dido.datasets.lerobot.processors.dido_processor import DIDOProcessor
from dido.datasets.lerobot.robot_video_dataset import format_task_prompt
from dido.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from dido.utils.pytorch_utils import set_global_seed
from dido.policy_release import validate_evaluation_config
from libero.libero import benchmark


class RemoteActionModel:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        cfg: DictConfig,
        torch_dtype: torch.dtype,
        timeout_s: float,
    ):
        self.host = host
        self.port = port
        self.cfg = cfg
        self.torch_dtype = torch_dtype
        self.timeout_s = timeout_s

    def infer_action(self, **kwargs):
        serializable_kwargs = {}
        for key, value in kwargs.items():
            if torch.is_tensor(value):
                serializable_kwargs[key] = value.detach().cpu()
            else:
                serializable_kwargs[key] = value
        response = request(
            self.host,
            self.port,
            {"cmd": "infer_action", "kwargs": serializable_kwargs},
            timeout_s=self.timeout_s,
        )
        if not response.get("ok", False):
            raise RuntimeError(
                "Remote action server failed: "
                f"{response.get('error')}\n{response.get('traceback', '')}"
            )
        return {"action": response["action"]}


def _predict_action_chunk_remote(
    obs: dict,
    task_description: str,
    model: RemoteActionModel,
    processor: DIDOProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
):
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        raise ValueError("Server-worker action eval does not support visualize_future_video=true.")

    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    video_num_inference_steps_cfg = cfg.EVALUATION.get("video_num_inference_steps", None)

    prompt_style = str(cfg.EVALUATION.get("prompt_style", "dido_template"))
    prompt = format_task_prompt(task_description, prompt_style=prompt_style)
    use_cached_text_context = bool(cfg.EVALUATION.get("use_cached_text_context", False))
    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
    )

    infer_kwargs = {
        "prompt": None if use_cached_text_context else prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
        "num_video_frames": _get_num_video_frames(cfg),
    }
    if video_num_inference_steps_cfg is not None:
        infer_kwargs["video_num_inference_steps"] = int(video_num_inference_steps_cfg)
    if bool(cfg.EVALUATION.get("sequential_video_then_action", False)):
        infer_kwargs["sequential_video_then_action"] = True
    if use_cached_text_context:
        context, context_mask = _load_cached_text_context(cfg, prompt)
        infer_kwargs["context"] = context.to(device=model_device, dtype=model.torch_dtype)
        infer_kwargs["context_mask"] = context_mask.to(device=model_device, dtype=torch.bool)

    pred = model.infer_action(**infer_kwargs)
    action = _denormalize_action(pred["action"], processor)[0]
    action[..., -1] = action[..., -1] * 2 - 1
    from experiments.libero.libero_utils import invert_gripper_action

    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    return action, imgs, None


def _patch_remote_predict() -> None:
    import experiments.libero.eval_libero_single as eval_single

    eval_single._predict_action_chunk = _predict_action_chunk_remote


def _read_task_file(path: Path) -> list[tuple[str, int]]:
    tasks = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            suite, task_id = line.split(",", 1)
            tasks.append((suite, int(task_id)))
    return tasks


def _has_completed_result(output_root: Path, suite: str, task_id: int) -> bool:
    suite_dir = output_root / suite
    if not suite_dir.is_dir():
        return False
    result_paths = list(suite_dir.glob(f"gpu*_task{task_id}_worker*_results.json"))
    result_paths.extend(suite_dir.glob(f"gpu*_task{task_id}_results.json"))
    for result_path in result_paths:
        try:
            with result_path.open("r", encoding="utf-8") as f:
                result = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if result.get("task_suite") == suite and int(result.get("task_id", -1)) == int(task_id):
            return True
    return False


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig) -> None:
    validate_evaluation_config(cfg)
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)
    if int(cfg.EVALUATION.get("env_num", 1)) != 1:
        raise ValueError("Server-worker eval currently supports EVALUATION.env_num=1 only.")

    env = evaluation_env()
    host = env.get("DIDO_ACTION_SERVER_HOST", "127.0.0.1")
    port = int(env["DIDO_ACTION_SERVER_PORT"])
    task_file = Path(env["DIDO_WORKER_TASK_FILE"])
    worker_id = env.get("DIDO_WORKER_ID", "worker")
    timeout_s = float(env.get("DIDO_ACTION_SERVER_TIMEOUT", "600"))

    OmegaConf.set_struct(cfg, False)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    remote_model = RemoteActionModel(
        host=host,
        port=port,
        cfg=cfg,
        torch_dtype=model_dtype,
        timeout_s=timeout_s,
    )
    response = request(host, port, {"cmd": "ping"}, timeout_s=timeout_s)
    if not response.get("ok", False):
        raise RuntimeError(f"Action server ping failed: {response}")

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: DIDOProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Worker %s using dataset stats: %s", worker_id, dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = int(cfg.data.train.num_frames) - 1 if action_horizon_cfg is None else int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    input_h = int(video_size[0])
    input_w = int(video_size[1])
    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    save_rollout_video_enabled = bool(cfg.EVALUATION.get("save_rollout_video", False))
    video_root = local_log_dir / "videos"
    if save_rollout_video_enabled:
        video_root.mkdir(parents=True, exist_ok=True)

    _patch_remote_predict()
    benchmark_dict = benchmark.get_benchmark_dict()
    tasks = _read_task_file(task_file)
    failures: list[str] = []
    resume_enabled = env.get("DIDO_EVAL_RESUME", "1") == "1"

    for suite, task_id in tasks:
        if resume_enabled and _has_completed_result(local_log_dir, suite, task_id):
            print(f"Worker {worker_id} skipping completed task: {suite}/{task_id}")
            continue

        task_start = time.time()
        cfg.EVALUATION.task_suite_name = suite
        cfg.EVALUATION.task_id = int(task_id)
        task_suite = benchmark_dict[suite]()
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        while len(initial_states) < int(cfg.EVALUATION.num_trials):
            initial_states.extend(initial_states[: (int(cfg.EVALUATION.num_trials) - len(initial_states))])

        results = {
            "task_suite": suite,
            "task_id": int(task_id),
            "task_description": None,
            "successes": 0,
            "total_episodes": int(cfg.EVALUATION.num_trials),
            "gpu_id": int(cfg.gpu_id),
            "worker_id": worker_id,
            "server_host": host,
            "server_port": port,
            "success_episodes": [],
            "failure_episodes": [],
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": 0,
        }

        try:
            task_results = run_single_task(
                task=task,
                initial_states=initial_states,
                model=remote_model,
                processor=processor,
                cfg=cfg,
                video_dir=video_root / suite,
                predicted_video_dir=local_log_dir / suite / "predicted_videos",
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device="cpu",
            )
            results.update(task_results)
            results["duration"] = time.time() - task_start
            output_dir = local_log_dir / suite
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"gpu{cfg.gpu_id}_task{task_id}_worker{worker_id}_results.json"
            with output_file.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, cls=NumpyEncoder)
            print(
                f"Worker {worker_id} task {suite}/{task_id} completed: "
                f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{suite},{task_id},{repr(exc)}")
            logging.exception("Worker %s task failed: %s/%s", worker_id, suite, task_id)
            break

    if failures:
        raise RuntimeError("Server-worker eval failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
