import logging
import json
import socketserver
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.eval_env import evaluation_env
from experiments.libero.action_server_rpc import recv_message, send_message
from experiments.libero.eval_libero_single import (
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _resolve_eval_device,
    _validate_visualize_future_video_cfg,
)
from dido.utils.pytorch_utils import set_global_seed
from dido.policy_release import validate_evaluation_config


class _ActionServerState:
    def __init__(self, model: torch.nn.Module):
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
            cmd = payload.get("cmd", "infer_action")
            if cmd != "infer_action":
                raise ValueError(f"Unsupported command: {cmd}")

            kwargs = payload["kwargs"]
            start = time.time()
            with state.lock, torch.inference_mode():
                if state.num_requests == 0 and evaluation_env().get("DIDO_VERIFY_LAST_DENOISING_CACHE") == "1":
                    from experiments.libero.verify_last_denoising_cache import verify_last_denoising_cache

                    with verify_last_denoising_cache(state.model, kwargs) as trace:
                        pred = state.model.infer_action(**kwargs)
                    logging.info("LAST_DENOISING_CACHE_VERIFIED %s", json.dumps(trace, sort_keys=True))
                else:
                    pred = state.model.infer_action(**kwargs)
                action = pred["action"].detach().cpu()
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
            logging.exception("Action server request failed")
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


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig) -> None:
    validate_evaluation_config(cfg)
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)

    env = evaluation_env()
    host = env.get("DIDO_ACTION_SERVER_HOST", "127.0.0.1")
    port = int(env["DIDO_ACTION_SERVER_PORT"])
    server_id = env.get("DIDO_ACTION_SERVER_ID", f"{host}:{port}")

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    logging.info("Starting action server %s on %s:%s device=%s dtype=%s", server_id, host, port, model_device, model_dtype)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt), cfg)
    model = model.to(model_device).eval()

    server = _ThreadingTCPServer((host, port), _ActionRequestHandler)
    server.state = _ActionServerState(model)  # type: ignore[attr-defined]
    logging.info("Action server %s ready on %s:%s", server_id, host, port)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
