import logging
import os
import socketserver
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.eval_env import evaluation_env
from experiments.robotwin.action_server_rpc import recv_message, send_message
from dido.datasets.lerobot.processors.dido_processor import DIDOProcessor
from dido.datasets.lerobot.robot_video_dataset import format_task_prompt
from dido.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from dido.utils.pytorch_utils import set_global_seed
from dido.policy_release import load_evaluation_checkpoint, validate_evaluation_config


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


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_path(path_value: Any, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_value))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


def _resolve_dataset_stats_path(cfg: DictConfig, ckpt_path: Path) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []
    if not _is_none_like(explicit):
        candidates.append(_resolve_path(explicit, base=PROJECT_ROOT))
    for parent in list(ckpt_path.parents)[:4]:
        candidates.append((parent / "dataset_stats.json").resolve())

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Pass "
        "EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


class RobotWinActionServerModel:
    def __init__(
        self,
        *,
        cfg: DictConfig,
        ckpt_path: Path,
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.model_dtype = model_dtype

        self.model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
        load_evaluation_checkpoint(self.model, str(ckpt_path), cfg)
        self.model = self.model.to(device).eval()

        self.processor: DIDOProcessor = instantiate(cfg.data.train.processor).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        action_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        self.action_horizon = action_horizon if action_horizon is not None else int(cfg.data.train.num_frames) - 1
        if self.action_horizon <= 0:
            raise ValueError(f"EVALUATION.action_horizon must be positive, got {self.action_horizon}")

        eval_steps = cfg.EVALUATION.get("num_inference_steps")
        self.num_inference_steps = int(eval_steps if eval_steps is not None else cfg.eval_num_inference_steps)
        self.sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))
        self.seed = _parse_optional_int(cfg.get("seed"))
        self.text_cfg_scale = float(cfg.EVALUATION.get("text_cfg_scale", 1.0))
        self.negative_prompt = str(cfg.EVALUATION.get("negative_prompt", ""))
        self.rand_device = str(cfg.EVALUATION.get("rand_device", "cpu"))
        self.tiled = bool(cfg.EVALUATION.get("tiled", False))
        self.prompt_style = str(cfg.EVALUATION.get("prompt_style", "dido_template"))
        self.num_video_frames = (
            int(cfg.data.train.num_frames) - 1
        ) // int(cfg.data.train.action_video_freq_ratio) + 1

    def _build_image_tensor(self, image_uint8: np.ndarray) -> torch.Tensor:
        image = np.asarray(image_uint8, dtype=np.uint8)
        if image.shape[:2] != (384, 320):
            image = _resize_rgb(image, (320, 384))
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image [H,W,3], got {image.shape}")
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.device,
            dtype=self.model_dtype,
        )
        return image_tensor * (2.0 / 255.0) - 1.0

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]
        state_batch = {
            "state": {
                state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0),
            }
        }
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")
        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    @torch.inference_mode()
    def infer_action(self, *, image_uint8: np.ndarray, state: np.ndarray, instruction: str) -> np.ndarray:
        prompt = format_task_prompt(instruction, prompt_style=self.prompt_style)
        image_tensor = self._build_image_tensor(image_uint8)
        proprio = self._normalize_state(np.asarray(state, dtype=np.float32))
        pred = self.model.infer_action(
            prompt=prompt,
            input_image=image_tensor,
            action_horizon=self.action_horizon,
            proprio=proprio,
            negative_prompt=self.negative_prompt,
            text_cfg_scale=self.text_cfg_scale,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=self.sigma_shift,
            seed=self.seed,
            rand_device=self.rand_device,
            tiled=self.tiled,
            num_video_frames=self.num_video_frames,
        )
        return self._denormalize_action(pred["action"])[0].astype(np.float32)


class _ActionServerState:
    def __init__(self, model: RobotWinActionServerModel):
        self.model = model
        self.lock = threading.Lock()
        self.num_requests = 0


class _ActionRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        state: _ActionServerState = self.server.state  # type: ignore[attr-defined]
        try:
            payload = recv_message(self.request)
            if payload == {"cmd": "ping"}:
                send_message(self.request, {"ok": True, "num_requests": state.num_requests})
                return
            if not isinstance(payload, dict):
                raise TypeError(f"Request payload must be dict, got {type(payload)}")
            if payload.get("cmd", "infer_action") != "infer_action":
                raise ValueError(f"Unsupported command: {payload.get('cmd')}")

            start = time.time()
            with state.lock:
                action = state.model.infer_action(
                    image_uint8=payload["image_uint8"],
                    state=payload["state"],
                    instruction=str(payload["instruction"]),
                )
                state.num_requests += 1
            send_message(
                self.request,
                {
                    "ok": True,
                    "action": action,
                    "duration": time.time() - start,
                    "num_requests": state.num_requests,
                },
            )
        except Exception as exc:  # noqa: BLE001
            logging.exception("RobotWin action server request failed")
            send_message(
                self.request,
                {
                    "ok": False,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                },
            )


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig) -> None:
    validate_evaluation_config(cfg)
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")

    env = evaluation_env()
    host = env.get("DIDO_ACTION_SERVER_HOST", "127.0.0.1")
    port = int(env["DIDO_ACTION_SERVER_PORT"])
    server_id = env.get("DIDO_ACTION_SERVER_ID", f"{host}:{port}")

    ckpt_path = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    dataset_stats_path = _resolve_dataset_stats_path(cfg, ckpt_path)

    device = str(cfg.EVALUATION.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"
    model_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))

    logging.info("Starting RobotWin action server %s on %s:%s device=%s", server_id, host, port, device)
    model = RobotWinActionServerModel(
        cfg=cfg,
        ckpt_path=ckpt_path,
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
    )
    server = _ThreadingTCPServer((host, port), _ActionRequestHandler)
    server.state = _ActionServerState(model)  # type: ignore[attr-defined]
    logging.info("RobotWin action server %s ready on %s:%s", server_id, host, port)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
