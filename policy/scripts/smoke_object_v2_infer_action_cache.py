import argparse
import json
import os
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from dido.runtime import create_dido


DEFAULT_TURBO_CKPT = os.environ.get("POLICY_VIDEO_INIT")
DEFAULT_STATS = os.environ.get("POLICY_STATS")
DEFAULT_DINO = os.environ.get("POLICY_DINO_ROOT")


def _require_explicit(name: str, value: float | None) -> float:
    if value is None:
        raise ValueError(f"`--{name}` must be set explicitly for this smoke.")
    return float(value)


def _configure_v2_model_cfg(args: argparse.Namespace, root: Path):
    model_cfg = OmegaConf.load(root / args.model_config)
    data_cfg = OmegaConf.load(root / args.data_config)
    cfg_root = OmegaConf.create({"model": model_cfg, "data": data_cfg})
    model_cfg = cfg_root.model

    model_cfg.video_dit_pretrained_path = str(Path(args.turbo_ckpt))
    model_cfg.skip_dit_load_from_pretrain = True
    model_cfg.skip_action_dit_load_from_pretrain = False
    model_cfg.load_text_encoder = False
    model_cfg.mot_checkpoint_mixed_attn = bool(args.gradient_checkpointing)
    model_cfg.video_dit_config.object_aware = True
    model_cfg.video_dit_config.object_aware_version = "v2_densebbox"
    model_cfg.video_dit_config.object_readout_layers = [7, 14, 22, 29]
    model_cfg.video_dit_config.object_dino_tokens = 17
    model_cfg.video_dit_config.object_dino_dim = 1024
    model_cfg.video_dit_config.object_bbox_frames = 33
    model_cfg.video_dit_config.v2_object_tokens = 4
    model_cfg.video_dit_config.v2_interaction_tokens = 4
    model_cfg.video_dit_config.v2_gripper_tokens = 4
    model_cfg.video_dit_config.video_attention_mask_mode = "object_prefix_current_frame_only"
    model_cfg.loss.lambda_video = 0.0
    model_cfg.loss.lambda_action = 1.0
    model_cfg.loss.lambda_bbox_giou = _require_explicit("lambda-bbox-giou", args.lambda_bbox_giou)
    model_cfg.loss.lambda_object_bbox_ft = _require_explicit(
        "lambda-object-bbox-ft",
        args.lambda_object_bbox_ft,
    )
    model_cfg.loss.lambda_gripper_bbox_ft = _require_explicit(
        "lambda-gripper-bbox-ft",
        args.lambda_gripper_bbox_ft,
    )
    model_cfg.loss.lambda_dino_v2_ft = _require_explicit("lambda-dino-v2-ft", args.lambda_dino_v2_ft)
    model_cfg.loss.object_dino_online = not args.disable_object_supervision
    model_cfg.loss.object_dino_model_path = str(Path(args.dino_model_path))
    model_cfg.loss.require_object_targets = not args.disable_object_supervision
    model_cfg.loss.action_only_video_context = True
    model_cfg.loss.video_condition_mode = args.video_condition_mode
    model_cfg.loss.use_predicted_future_latent_condition = bool(args.use_predicted_future_latent_condition)
    model_cfg.loss.video_condition_num_inference_steps = int(args.video_condition_steps)
    model_cfg.loss.video_condition_detach = False
    model_cfg.mot_video_kv_merge.enabled = bool(args.enable_kv_merge)
    model_cfg.mot_video_kv_merge.mode = str(args.kv_merge_mode)
    model_cfg.mot_video_kv_merge.camera_split_cols = [7, 7]
    model_cfg.mot_video_kv_merge.future_topk_per_camera = [16, 8]
    model_cfg.mot_video_kv_merge.future_pool_hw_per_camera = json.loads(
        args.future_pool_hw_per_camera_json
    )
    model_cfg.mot_video_kv_merge.future_topk_per_frame = 24
    model_cfg.mot_video_kv_merge.future_pool_hw = [2, 4]
    model_cfg.mot_video_kv_merge.soft_pool_tokens_per_camera = [int(x) for x in args.soft_pool_tokens_per_camera]
    model_cfg.mot_video_kv_merge.soft_pool_temperature = float(args.soft_pool_temperature)
    model_cfg.mot_video_kv_merge.soft_pool_dynamic_weight = float(args.soft_pool_dynamic_weight)
    model_cfg.mot_video_kv_merge.soft_pool_spatial_weight = float(args.soft_pool_spatial_weight)
    model_cfg.mot_video_kv_merge.soft_pool_dynamic_sigma = float(args.soft_pool_dynamic_sigma)
    model_cfg.mot_video_kv_merge.soft_pool_spatial_sigma = float(args.soft_pool_spatial_sigma)
    if args.soft_pool_regions_json is not None:
        model_cfg.mot_video_kv_merge.soft_pool_regions = json.loads(args.soft_pool_regions_json)
    if args.dynamic_refine_region_json is not None:
        model_cfg.mot_video_kv_merge.dynamic_refine_region = json.loads(
            args.dynamic_refine_region_json
        )
    if args.future_pool_regions_json is not None:
        model_cfg.mot_video_kv_merge.future_pool_regions = json.loads(
            args.future_pool_regions_json
        )

    train_cfg = cfg_root.data.train
    if args.dataset_dir is not None:
        train_cfg.dataset_dirs = [str(Path(args.dataset_dir))]
    if args.episode_indices_path is not None:
        train_cfg.episode_indices_path = str(Path(args.episode_indices_path))
    train_cfg.pretrained_norm_stats = str(Path(args.pretrained_norm_stats))
    if args.text_embedding_cache_dir is not None:
        train_cfg.text_embedding_cache_dir = str(Path(args.text_embedding_cache_dir))
    if args.val_set_proportion is not None:
        train_cfg.val_set_proportion = float(args.val_set_proportion)
    if args.is_training_set is not None:
        train_cfg.is_training_set = args.is_training_set == "true"
    train_cfg.object_gripper_annotation_root = str(Path(args.annotation_root))
    train_cfg.object_bbox_layout = str(args.object_bbox_layout)
    train_cfg.return_object_gripper_bbox_traj = not args.disable_object_supervision
    train_cfg.require_object_gripper_bbox_traj = not args.disable_object_supervision
    train_cfg.return_sample_metadata = not args.disable_object_supervision
    train_cfg.prompt_style = str(args.prompt_style)
    return model_cfg, train_cfg


def _make_model(model_cfg, *, device: torch.device, dtype: torch.dtype):
    model_kwargs = OmegaConf.to_container(model_cfg, resolve=True)
    model_kwargs.pop("_target_", None)
    model = create_dido(
        **model_kwargs,
        model_dtype=dtype,
        device=str(device),
    )
    model.eval()
    return model


def _append_context_proprio(model, sample: dict, device: torch.device):
    context = sample["context"].unsqueeze(0).to(device=device, dtype=model.torch_dtype)
    context_mask = sample["context_mask"].unsqueeze(0).to(device=device, dtype=torch.bool)
    proprio = sample["proprio"][0].unsqueeze(0).to(device=device, dtype=model.torch_dtype)
    return model._append_proprio_to_context(
        context=context,
        context_mask=context_mask,
        proprio=proprio,
    )


@torch.no_grad()
def _compare_full_and_cached_action_noise(
    model,
    sample: dict,
    *,
    device: torch.device,
    seed: int,
    atol: float,
) -> dict:
    input_image = sample["video"][:, 0].unsqueeze(0).to(device=device, dtype=model.torch_dtype)
    first_frame_latents = model._encode_input_image_latents_tensor(input_image=input_image)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    context, context_mask = _append_context_proprio(model, sample, device)

    action_horizon = int(sample["action"].shape[0])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents_action = torch.randn(
        (1, action_horizon, model.action_expert.action_dim),
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    ).to(device=device, dtype=model.torch_dtype)
    timestep_action = torch.full(
        (1,),
        fill_value=0.5,
        device=device,
        dtype=model.torch_dtype,
    )

    pred_full = model._predict_action_noise(
        first_frame_latents=first_frame_latents,
        latents_action=latents_action,
        timestep_action=timestep_action,
        context=context,
        context_mask=context_mask,
        fuse_vae_embedding_in_latents=fuse_flag,
    )

    timestep_video = torch.zeros(
        (first_frame_latents.shape[0],),
        dtype=first_frame_latents.dtype,
        device=device,
    )
    video_pre = model.video_expert.pre_dit(
        x=first_frame_latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    object_token_count = int(video_pre["meta"].get("object_token_count", 0))
    tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
    if object_token_count != 29:
        raise AssertionError(f"Expected 29 V2 object prefix tokens, got {object_token_count}.")

    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=action_horizon,
        video_tokens_per_frame=tokens_per_frame,
        device=video_pre["tokens"].device,
        video_object_token_count=object_token_count,
    )
    expected_total = video_seq_len + action_horizon
    if attention_mask.shape != (expected_total, expected_total):
        raise AssertionError(
            f"Joint attention mask shape mismatch: {tuple(attention_mask.shape)} vs "
            f"({expected_total}, {expected_total})."
        )
    if not bool(attention_mask[video_seq_len:, :video_seq_len].all().item()):
        raise AssertionError("Action rows must see object prefix plus the current-frame video tokens in infer_action.")

    video_kv_cache = model.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={
            "context": video_pre["context"],
            "mask": video_pre["context_mask"],
        },
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    pred_cached = model._predict_action_noise_with_cache(
        latents_action=latents_action,
        timestep_action=timestep_action,
        context=context,
        context_mask=context_mask,
        video_kv_cache=video_kv_cache,
        attention_mask=attention_mask,
        video_seq_len=video_seq_len,
    )
    if pred_full.shape != pred_cached.shape:
        raise AssertionError(f"Full/cache prediction shape mismatch: {pred_full.shape} vs {pred_cached.shape}.")
    if not torch.isfinite(pred_full).all() or not torch.isfinite(pred_cached).all():
        raise AssertionError("Full/cache action predictions must be finite.")
    max_abs = float((pred_full.float() - pred_cached.float()).abs().max().item())
    mean_abs = float((pred_full.float() - pred_cached.float()).abs().mean().item())
    if max_abs > atol:
        raise AssertionError(f"Full/cache action prediction drift too large: max_abs={max_abs} > atol={atol}.")
    return {
        "video_seq_len": video_seq_len,
        "tokens_per_frame": tokens_per_frame,
        "object_token_count": object_token_count,
        "action_horizon": action_horizon,
        "full_cache_max_abs": max_abs,
        "full_cache_mean_abs": mean_abs,
    }


@torch.no_grad()
def _check_merged_video_cache(model, sample: dict, *, device: torch.device, num_video_frames: int) -> dict:
    input_image = sample["video"][:, 0].unsqueeze(0).to(device=device, dtype=model.torch_dtype)
    first_frame_latents = model._encode_input_image_latents_tensor(input_image=input_image)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    context, context_mask = _append_context_proprio(model, sample, device)
    if model.video_condition_mode == "predicted_latent_cache":
        prepared = model._prepare_predicted_latent_cache_video_condition(
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            num_video_frames=int(num_video_frames),
            fuse_vae_embedding_in_latents=fuse_flag,
            action_seq_len=int(sample["action"].shape[0]),
            collect_object_readouts=False,
        )
        video_pre = prepared["video_pre"]
        video_seq_len = int(video_pre["tokens"].shape[1])
        video_kv_cache = prepared["video_kv_cache"]
    else:
        video_condition_latents = model._build_action_video_condition_latents(
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            num_video_frames=int(num_video_frames),
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        timestep_video = torch.zeros((1,), dtype=video_condition_latents.dtype, device=device)
        video_pre = model.video_expert.pre_dit(
            x=video_condition_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        attention_mask = model._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=int(sample["action"].shape[0]),
            video_tokens_per_frame=tokens_per_frame,
            device=video_pre["tokens"].device,
            video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
        )
        video_kv_cache = model.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            kv_merge_config=model._video_kv_merge_config_for_prefill(video_pre),
        )
    if not video_kv_cache:
        raise AssertionError("Merged video K/V cache is empty.")
    merged_seq_len = int(video_kv_cache[0]["k"].shape[1])
    if merged_seq_len >= video_seq_len:
        raise AssertionError(f"Expected merged seq len < original, got {merged_seq_len} >= {video_seq_len}.")
    meta = video_kv_cache[0].get("merge_meta", {})
    if int(meta.get("merged_seq_len", -1)) != merged_seq_len:
        raise AssertionError(f"merge_meta merged_seq_len mismatch: {meta}")
    expected_mode = str(model.mot_video_kv_merge.get("mode", "camera_aware_dynamic_topk_pool"))
    actual_mode = str(meta.get("mode", "camera_aware_dynamic_topk_pool"))
    if actual_mode != expected_mode:
        raise AssertionError(f"KV merge mode mismatch: expected={expected_mode!r}, actual={actual_mode!r}, meta={meta}")
    return {
        "kv_merge_enabled": True,
        "kv_merge_mode": actual_mode,
        "kv_merge_original_seq_len": video_seq_len,
        "kv_merge_merged_seq_len": merged_seq_len,
        "kv_merge_future_topk_per_frame": int(meta.get("future_topk_per_frame", -1)),
        "kv_merge_future_pool_tokens_per_frame": int(meta.get("future_pool_tokens_per_frame", -1)),
        "kv_merge_future_soft_pool_tokens_per_frame": int(meta.get("future_soft_pool_tokens_per_frame", -1)),
    }


@torch.no_grad()
def _run_public_infer_action(
    model,
    sample: dict,
    *,
    device: torch.device,
    seed: int,
    steps: int,
    num_video_frames: int,
) -> dict:
    action_horizon = int(sample["action"].shape[0])
    input_image = sample["video"][:, 0].to(device=device, dtype=model.torch_dtype)
    output = model.infer_action(
        prompt=None,
        input_image=input_image,
        action_horizon=action_horizon,
        num_video_frames=int(num_video_frames),
        proprio=sample["proprio"][0],
        context=sample["context"],
        context_mask=sample["context_mask"],
        num_inference_steps=steps,
        seed=seed,
        rand_device="cpu",
    )
    action = output["action"]
    expected_shape = (action_horizon, model.action_expert.action_dim)
    if tuple(action.shape) != expected_shape:
        raise AssertionError(f"infer_action output shape mismatch: {tuple(action.shape)} vs {expected_shape}.")
    if not torch.isfinite(action).all():
        raise AssertionError("infer_action output contains non-finite values.")
    return {
        "infer_action_shape": list(action.shape),
        "infer_action_absmean": float(action.abs().mean().item()),
        "infer_action_std": float(action.std().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DIDO V2 cached infer_action smoke aligned with S7 action-only training config.")
    parser.add_argument("--model-config", default="configs/model/dido.yaml")
    parser.add_argument("--data-config", default="configs/data/libero_2cam.yaml")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--episode-indices-path", default=None)
    parser.add_argument("--expect-robotwin-clean", action="store_true")
    parser.add_argument("--text-embedding-cache-dir", default=None)
    parser.add_argument("--prompt-style", default="turbo_instruction")
    parser.add_argument("--val-set-proportion", type=float, default=None)
    parser.add_argument("--is-training-set", choices=("true", "false"), default=None)
    parser.add_argument("--annotation-root", default="data/libero_mujoco3.3.2")
    parser.add_argument("--object-bbox-layout", default="libero_left_half")
    parser.add_argument("--pretrained-norm-stats", default=DEFAULT_STATS, required=DEFAULT_STATS is None)
    parser.add_argument("--turbo-ckpt", default=DEFAULT_TURBO_CKPT, required=DEFAULT_TURBO_CKPT is None)
    parser.add_argument("--dino-model-path", default=DEFAULT_DINO, required=DEFAULT_DINO is None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num-inference-steps", type=int, default=2)
    parser.add_argument("--num-video-frames", type=int, default=33)
    parser.add_argument("--full-cache-atol", type=float, default=0.08)
    parser.add_argument("--enable-kv-merge", action="store_true")
    parser.add_argument("--kv-merge-mode", default="camera_aware_dynamic_topk_pool")
    parser.add_argument("--future-pool-hw-per-camera-json", default="[[2, 2], [2, 2]]")
    parser.add_argument("--soft-pool-tokens-per-camera", type=int, nargs=2, default=(20, 12))
    parser.add_argument("--soft-pool-temperature", type=float, default=1.0)
    parser.add_argument("--soft-pool-dynamic-weight", type=float, default=1.0)
    parser.add_argument("--soft-pool-spatial-weight", type=float, default=1.0)
    parser.add_argument("--soft-pool-dynamic-sigma", type=float, default=0.20)
    parser.add_argument("--soft-pool-spatial-sigma", type=float, default=0.35)
    parser.add_argument("--soft-pool-regions-json", default=None)
    parser.add_argument("--dynamic-refine-region-json", default=None)
    parser.add_argument("--future-pool-regions-json", default=None)
    parser.add_argument("--disable-object-supervision", action="store_true")
    parser.add_argument("--video-condition-mode", default=None)
    parser.add_argument("--use-predicted-future-latent-condition", action="store_true")
    parser.add_argument("--video-condition-steps", type=int, default=1)
    parser.add_argument("--lambda-object-bbox-ft", type=float, default=None)
    parser.add_argument("--lambda-gripper-bbox-ft", type=float, default=None)
    parser.add_argument("--lambda-dino-v2-ft", type=float, default=None)
    parser.add_argument("--lambda-bbox-giou", type=float, default=None)
    parser.add_argument("--expected-merged-seq-len", type=int, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model_cfg, train_cfg = _configure_v2_model_cfg(args, root)

    print("[smoke-infer] instantiate dataset", flush=True)
    dataset = instantiate(train_cfg)
    print(f"[smoke-infer] dataset ready len={len(dataset)}", flush=True)
    if args.expect_robotwin_clean:
        selected = next(iter(dataset.lerobot_dataset.selected_episode_indices.values()))
        if len(selected) != 2500 or any(int(index) % 550 >= 50 for index in selected):
            raise AssertionError("Dataset is not the complete clean2500 RobotWin subset")
    print(f"[smoke-infer] fetch sample index={int(args.index)}", flush=True)
    sample = dataset[int(args.index)]
    print(
        "[smoke-infer] sample ready "
        f"video={tuple(sample['video'].shape)} action={tuple(sample['action'].shape)}",
        flush=True,
    )
    print("[smoke-infer] create model", flush=True)
    model = _make_model(model_cfg, device=device, dtype=dtype)

    if str(getattr(model.video_expert, "object_aware_version", "")) != "v2_densebbox":
        raise AssertionError("Model must be configured with `object_aware_version='v2_densebbox'`.")
    if not bool(getattr(model, "action_only_video_context", False)):
        raise AssertionError("Model must be configured with `action_only_video_context=true`.")

    if bool(args.enable_kv_merge):
        print("[smoke-infer] check merged video cache", flush=True)
        compare = _check_merged_video_cache(
            model,
            sample,
            device=device,
            num_video_frames=int(args.num_video_frames),
        )
        if (
            args.expected_merged_seq_len is not None
            and compare["kv_merge_merged_seq_len"] != int(args.expected_merged_seq_len)
        ):
            raise AssertionError(
                f"Expected merged cache length {args.expected_merged_seq_len}, got "
                f"{compare['kv_merge_merged_seq_len']}"
            )
    else:
        print("[smoke-infer] compare full/cache action noise", flush=True)
        compare = _compare_full_and_cached_action_noise(
            model,
            sample,
            device=device,
            seed=int(args.seed),
            atol=float(args.full_cache_atol),
        )
    print("[smoke-infer] run public infer_action", flush=True)
    infer = _run_public_infer_action(
        model,
        sample,
        device=device,
        seed=int(args.seed),
        steps=int(args.num_inference_steps),
        num_video_frames=int(args.num_video_frames),
    )

    print(
        {
            "sample_index": int(args.index),
            "dataset_name": sample.get("dataset_name"),
            "frame_index": int(sample["frame_index"].item()) if "frame_index" in sample else None,
            "video": list(sample["video"].shape),
            "action": list(sample["action"].shape),
            "video_dit_path": model.model_paths["video_dit"],
            **compare,
            **infer,
        }
    )


if __name__ == "__main__":
    main()
