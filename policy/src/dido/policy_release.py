"""Opt-in release boundaries; legacy training/loading semantics stay unchanged."""

from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
import inspect
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from .prompt_styles import canonical_prompt_style


def release_enabled(cfg):
    return bool(OmegaConf.select(cfg, "policy_release.enabled", default=False))


def require_path(value, label, *, directory=False):
    if value is None or not str(value).strip():
        raise ValueError(f"{label} must be explicitly provided.")
    path = Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def configure_local_assets(cfg, *, text_only=False):
    root = require_path(cfg.policy_assets_root, "policy_assets_root", directory=True)
    if not cfg.model.redirect_common_files:
        raise ValueError("Release recipes require redirect_common_files=true.")
    common = root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    if not text_only:
        require_path(common / "Wan2.2_VAE.safetensors", "VAE")
    if text_only or cfg.model.load_text_encoder:
        require_path(common / "models_t5_umt5-xxl-enc-bf16.safetensors", "T5 encoder")
        require_path(
            root / str(cfg.model.tokenizer_model_id) / "google/umt5-xxl",
            "tokenizer", directory=True,
        )
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(root)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"


def validate_training_inputs(cfg):
    if not cfg.get("policy_recipe"):
        return
    configure_local_assets(cfg)
    require_path(cfg.model.video_dit_pretrained_path, "DMD video initialization")
    require_path(cfg.model.action_dit_pretrained_path, "ActionDiT initialization")
    require_path(cfg.model.loss.object_dino_model_path, "DINO teacher", directory=True)
    require_path(cfg.data.train.pretrained_norm_stats, "training statistics")
    require_path(cfg.data.train.text_embedding_cache_dir, "text cache", directory=True)
    require_path(cfg.data.train.object_gripper_annotation_root, "annotations", directory=True)
    for path in cfg.data.train.dataset_dirs:
        require_path(path, "dataset", directory=True)
    if cfg.model.skip_action_dit_load_from_pretrain:
        raise ValueError("Release training must load its ActionDiT initialization.")


def validate_evaluation_config(cfg):
    """Validate before model allocation; no fallback to nearby experiment assets."""
    if not release_enabled(cfg):
        return
    candidate = cfg.policy_release.candidate_id
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("policy_release.candidate_id must identify an explicit candidate.")
    cfg.ckpt = str(require_path(cfg.ckpt, "candidate checkpoint"))
    stats = require_path(cfg.EVALUATION.dataset_stats_path, "candidate dataset statistics")
    cfg.EVALUATION.dataset_stats_path = str(stats)
    with stats.open(encoding="utf-8") as handle:
        if not isinstance(json.load(handle), dict):
            raise ValueError("Dataset statistics must be a JSON object.")
    loss = cfg.model.loss
    if (
        loss.video_condition_mode != "predicted_latent_cache"
        or not loss.use_predicted_future_latent_condition
        or int(loss.video_condition_num_inference_steps) != 1
        or int(cfg.EVALUATION.num_inference_steps) != 2
    ):
        raise ValueError("Release inference requires predicted_latent_cache video=1/action=2.")
    if cfg.EVALUATION.get("video_num_inference_steps") is not None:
        raise ValueError("Use model.loss.video_condition_num_inference_steps; leave EVALUATION.video_num_inference_steps=null.")
    if cfg.EVALUATION.get("visualize_future_video", False) or cfg.EVALUATION.get("sequential_video_then_action", False):
        raise ValueError("Release 1+2 uses infer_action without alternate video rendering.")
    if cfg.model.video_dit_config.video_attention_mask_mode != "object_prefix_current_frame_only":
        raise ValueError("Release policy requires object_prefix_current_frame_only.")
    if not cfg.model.mot_video_kv_merge.enabled or cfg.model.mot_video_kv_merge.mode != "region_aware_dynamic_block_refine_pool":
        raise ValueError("Release policy requires region_aware_dynamic_block_refine_pool.")
    if canonical_prompt_style(cfg.EVALUATION.prompt_style) != "dido_progress_instruction":
        raise ValueError("Release policy requires the training progress prompt.")
    if (
        not cfg.model.skip_dit_load_from_pretrain
        or not cfg.model.skip_action_dit_load_from_pretrain
        or cfg.model.video_dit_pretrained_path is not None
        or cfg.model.action_dit_pretrained_path is not None
        or loss.object_dino_online
    ):
        raise ValueError("Complete-policy inference must skip independent DiT initialization and DINO teacher loading.")
    if cfg.EVALUATION.get("use_cached_text_context", False):
        if cfg.model.load_text_encoder:
            raise ValueError("Cached text mode requires model.load_text_encoder=false.")
        require_path(cfg.EVALUATION.text_embedding_cache_dir, "evaluation text cache", directory=True)
    elif not cfg.model.load_text_encoder:
        raise ValueError("Online prompt encoding requires model.load_text_encoder=true.")
    configure_local_assets(cfg)
    logging.info("Explicit policy candidate=%s; checkpoint=%s; stats=%s; protocol=1+2", candidate, cfg.ckpt, stats)


def _validate_state(module, state, label):
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Complete policy requires a nonempty {label} state dict.")
    expected = module.state_dict()
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    if missing or extra:
        raise ValueError(f"{label} key mismatch: missing={missing}, unexpected={extra}")
    for key, target in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape:
            raise ValueError(f"{label}.{key} tensor shape/type mismatch.")


def load_complete_policy_checkpoint(model, path):
    """Require both experts and proprio before mutating any model parameters."""
    path = require_path(path, "complete policy checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or "mot" not in payload:
        raise ValueError("Complete policy checkpoint requires `mot`; legacy `dit` is not accepted.")
    _validate_state(model.mot, payload["mot"], "mot")
    proprio = getattr(model, "proprio_encoder", None)
    if proprio is None:
        raise ValueError("Release policy requires a configured proprio_encoder.")
    if "proprio_encoder" not in payload:
        raise ValueError("Complete policy checkpoint requires `proprio_encoder`.")
    _validate_state(proprio, payload["proprio_encoder"], "proprio_encoder")
    model.mot.load_state_dict(payload["mot"], strict=True)
    proprio.load_state_dict(payload["proprio_encoder"], strict=True)
    return payload.get("step")


@contextmanager
def verify_one_video_two_actions(model):
    trace = {"video_calls": 0, "prefill_calls": 0, "action_calls": 0}
    last_cache = None
    original_video = model.video_expert.pre_dit
    original_prefill = model.mot.prefill_video_cache
    original_action = model._predict_action_noise_with_cache

    def video(*args, **kwargs):
        trace["video_calls"] += 1
        if trace["video_calls"] != 1 or not bool(torch.all(kwargs["timestep"] > 0)):
            raise RuntimeError("1+2 guard: unexpected extra/t=0 video forward.")
        return original_video(*args, **kwargs)

    def prefill(*args, **kwargs):
        nonlocal last_cache
        trace["prefill_calls"] += 1
        if trace["prefill_calls"] != 1:
            raise RuntimeError("1+2 guard: extra video cache prefill.")
        result = original_prefill(*args, **kwargs)
        if not isinstance(result, dict) or "video_tokens" not in result or not result.get("kv_cache"):
            raise RuntimeError("1+2 guard: cache must come from video denoising.")
        last_cache = result["kv_cache"]
        return result

    def action(*args, **kwargs):
        if trace["video_calls"] != 1 or trace["prefill_calls"] != 1 or kwargs["video_kv_cache"] is not last_cache:
            raise RuntimeError("1+2 guard: action must reuse the final video denoising cache.")
        trace["action_calls"] += 1
        if trace["action_calls"] > 2:
            raise RuntimeError("1+2 guard: extra action forward.")
        return original_action(*args, **kwargs)

    with patch.object(model.video_expert, "pre_dit", video), patch.object(model.mot, "prefill_video_cache", prefill), patch.object(model, "_predict_action_noise_with_cache", action):
        yield trace
        if trace != {"video_calls": 1, "prefill_calls": 1, "action_calls": 2}:
            raise RuntimeError(f"1+2 guard: incorrect actual call counts: {trace}")
        logging.info("POLICY_1PLUS2_VERIFIED %s", trace)


def load_evaluation_checkpoint(model, path, cfg=None):
    if cfg is None or not release_enabled(cfg):
        return model.load_checkpoint(path)
    step = load_complete_policy_checkpoint(model, path)
    original = model.infer_action
    signature = inspect.signature(original)

    @wraps(original)
    def guarded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if int(bound.arguments["num_inference_steps"]) != 2:
            raise ValueError("Release policy request must use exactly two action steps.")
        with verify_one_video_two_actions(model):
            return original(*args, **kwargs)

    model.infer_action = guarded
    logging.info("Complete policy loaded strictly (step=%s); every inference request is guarded.", step)
    return step
