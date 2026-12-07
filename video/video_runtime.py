"""CPU-only path resolution and preflight shared by the video entrypoints."""

import argparse
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
FORMAL_CONFIGS = {
    ("libero", "ft"): "configs/robot_finetune/libero_ft.yaml",
    ("libero", "dmd"): "configs/libero_dmd.yaml",
    ("robotwin", "ft"): "configs/robot_finetune/robotwin_ft.yaml",
    ("robotwin", "dmd"): "configs/robotwin_dmd.yaml",
}


class AssetError(ValueError):
    """A missing or invalid external input, before any model/GPU work."""


def existing_path(value, label, kind="file"):
    if value is None or not str(value).strip():
        raise AssetError(f"Missing {label}; supply the documented argument or environment variable.")
    path = Path(str(value)).expanduser().resolve()
    valid = path.is_dir() if kind == "dir" else path.is_file()
    if not valid:
        # Do not echo arbitrary configuration values or credentials.
        raise AssetError(f"{label} must point to an existing {kind}.")
    return path


def env_path(name, kind="file"):
    return existing_path(os.environ.get(name), name, kind)


def model_directory(name):
    root = env_path("DIDO_WAN_MODELS_ROOT", "dir")
    return existing_path(root / name, f"DIDO_WAN_MODELS_ROOT/{name}", "dir")


def model_file(name, relative):
    return str(existing_path(model_directory(name) / relative, f"{name}/{relative}"))


def check_wan_assets(name="Wan2.2-TI2V-5B"):
    directory = model_directory(name)
    for relative in ("config.json", "models_t5_umt5-xxl-enc-bf16.pth"):
        existing_path(directory / relative, f"{name}/{relative}")
    existing_path(directory / "google/umt5-xxl", f"{name}/google/umt5-xxl", "dir")
    model_file("Wan2.2-TI2V-5B", "Wan2.2_VAE.pth")
    if not any(directory.glob("*.safetensors")) and not any(directory.glob("diffusion_pytorch_model*.bin")):
        raise AssetError("Wan transformer weights are missing from the configured model directory.")


def resolve_csv_path(value, csv_path):
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else Path(csv_path).resolve().parent / path)


def load_config(path, *, defaults=True, resolve=False):
    from omegaconf import OmegaConf

    path = Path(path).expanduser()
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    config = OmegaConf.load(existing_path(path, "config_path"))
    if defaults:
        config = OmegaConf.merge(OmegaConf.load(ROOT / "configs/default_config.yaml"), config)
    if resolve:
        resolve_config(config)
    return config


def resolve_config(config):
    from omegaconf import OmegaConf

    missing = set()

    def required_env(value):
        if isinstance(value, dict):
            for item in value.values():
                required_env(item)
        elif isinstance(value, list):
            for item in value:
                required_env(item)
        elif isinstance(value, str):
            missing.update(name for name in re.findall(r"\$\{oc\.env:([A-Z][A-Z0-9_]*)\}", value) if not os.environ.get(name))

    required_env(OmegaConf.to_container(config, resolve=False))
    if missing:
        raise AssetError("Missing required environment variables: " + ", ".join(sorted(missing)))
    try:
        OmegaConf.resolve(config)
    except Exception:
        # OmegaConf errors can include full key values. Never forward them.
        raise AssetError("Configuration environment references are unresolved; set the documented DIDO_* assets.") from None
    return config


def configure_logging(config, enabled=False):
    config.disable_wandb = not enabled
    # Keep credentials out of the config serialized by trainers.
    config.pop("wandb_key", None)
    config.wandb_host = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
    config.wandb_entity = os.environ.get("WANDB_ENTITY") or None
    config.wandb_project = os.environ.get("WANDB_PROJECT", "dido-video")
    config.wandb_save_dir = str(Path(config.logdir) / "wandb")
    if enabled and not os.environ.get("WANDB_API_KEY"):
        raise AssetError("--enable-wandb requires WANDB_API_KEY (never stored in config).")


def logging_config(config):
    from omegaconf import OmegaConf

    blocked = {"wandb_key", "api_key", "password", "secret", "access_token", "authorization", "_wandb"}

    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if str(key).lower() not in blocked}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    # Remove sensitive fields before interpolation so unset credentials are never resolved.
    plain = clean(OmegaConf.to_container(config, resolve=False))
    return OmegaConf.to_container(OmegaConf.create(plain), resolve=True)


def check_dmd_recipe(config):
    if config.get("trainer") != "score_distillation_wan22":
        raise AssetError("DMD training requires trainer=score_distillation_wan22.")
    if config.get("distribution_loss") != "dmd":
        raise AssetError("DMD training requires distribution_loss=dmd.")


def check_training_assets(config, *, distributed=False):
    resolve_config(config)
    check_wan_assets(config.generator_name)
    existing_path(config.get("data_path"), "data_path / DIDO_<DATASET>_CSV")
    if config.get("object_aware") and config.get("object_aware_version") == "v2_densebbox":
        annotation = existing_path(config.get("object_gripper_annotation_root"), "object_gripper_annotation_root", "dir")
        pairs = [
            p for p in annotation.glob("*/annotations/episode_sam3_bboxes_from_dino_final.jsonl")
            if (p.parent / "episode_gripper_state_bboxes_final.jsonl").is_file()
        ]
        if not pairs:
            raise AssetError("Annotation root needs dataset/annotations object and gripper JSONL pairs.")
    cache = config.get("object_dino_cache_root")
    if cache:
        from video_cache import check_cache_assets

        cache = existing_path(cache, "object_dino_cache_root", "dir")
        try:
            check_cache_assets(config.data_path, cache, expected_layout=config.get("object_bbox_layout"))
        except ValueError as exc:
            raise AssetError(str(exc)) from None
    elif config.get("object_dino_supervision"):
        existing_path(config.get("object_dino_model_path"), "DINOv2 model directory", "dir")
    for field in ("generator_ckpt", "init_all_dmd_models_from_ckpt"):
        if config.get(field):
            existing_path(config[field], field)
    if not config.get("logdir"):
        raise AssetError("Set --logdir or DIDO_OUTPUT_ROOT for training outputs.")
    if distributed:
        missing = [key for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT") if key not in os.environ]
        if missing:
            raise AssetError("Training requires torchrun; missing " + ", ".join(missing))


def inference_config(path):
    # Inference needs model structure, not training data/teacher/logging assets.
    from omegaconf import OmegaConf

    full = load_config(path, defaults=False)
    keys = ("model_name", "generator_name", "model_kwargs", "timestep_shift",
            "denoising_step_list", "warp_denoising_step", "h", "w", "num_frames", "image_or_video_shape")
    config = OmegaConf.create({key: full[key] for key in keys if key in full})
    return resolve_config(config)


def cli_error(exc):
    print(f"video preflight: {exc}", file=sys.stderr)
    raise SystemExit(2)


def data_preflight(script, argv=None):
    """Validate/inject external inputs before data tools import torch."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        return argv
    requirements = {
        "export_object_gripper_v2_full.py": [("--data-root", "DIDO_LIBERO_DATA_ROOT", "dir")],
        "export_libero_turbo_dataset.py": [("--data-root", "DIDO_LIBERO_DATA_ROOT", "dir")],
        "export_robotwin_turbo_dataset.py": [("--data-root", "DIDO_ROBOTWIN_DATA_ROOT", "dir")],
        "audit_object_gripper_annotations.py": [("--data-root", "DIDO_LIBERO_ANNOTATIONS", "dir")],
        "build_object_gripper_v2_dinov3_cache.py": [
            ("--csv", "DIDO_LIBERO_CSV", "file"), ("--annotation-root", "DIDO_LIBERO_ANNOTATIONS", "dir"),
            ("--model-path", "DIDO_DINOV3_MODEL", "dir")],
        "build_object_gripper_v2_dinov3_cache_sharded.py": [
            ("--csv", "DIDO_ROBOTWIN_CSV", "file"), ("--annotation-root", "DIDO_ROBOTWIN_ANNOTATIONS", "dir"),
            ("--model-path", "DIDO_DINOV3_MODEL", "dir")],
        "verify_v2_dataloader.py": [("--csv", "DIDO_LIBERO_CSV", "file"), ("--annotation-root", "DIDO_LIBERO_ANNOTATIONS", "dir")],
        "merge_object_gripper_v2_dinov3_cache.py": [
            ("--csv", "DIDO_MERGED_CSV", "file"), ("--base-cache", "DIDO_BASE_DINO_CACHE", "dir"),
            ("--extra-cache", "DIDO_EXTRA_DINO_CACHE", "dir")],
        "update_object_gripper_v2_prompt_template.py": [("--csv", "DIDO_LIBERO_CSV", "file")],
    }
    parser = argparse.ArgumentParser(add_help=False)
    required = requirements.get(script, [])
    for flag, env, kind in required:
        parser.add_argument(flag, default=os.environ.get(env))
    parser.add_argument("--output-dir")
    parser.add_argument("--merge-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    for flag, env, kind in required:
        if flag in ("--model-path", "--annotation-root") and args.merge_only:
            continue
        value = getattr(args, flag[2:].replace("-", "_"))
        path = existing_path(value, f"{flag} or {env}", kind)
        if not any(x == flag or x.startswith(flag + "=") for x in argv):
            argv += [flag, str(path)]
    if "export_" in script or "build_object_gripper" in script or script == "merge_object_gripper_v2_dinov3_cache.py":
        if not args.output_dir:
            raise AssetError("Supply --output-dir explicitly for generated data/cache; no research-directory fallback.")
    return argv


def bootstrap_data(script):
    try:
        sys.argv[1:] = data_preflight(script)
        if "--check-assets" in sys.argv:
            print("Data asset preflight passed; no data processing was run.")
            raise SystemExit(0)
    except AssetError as exc:
        cli_error(exc)


def evaluation_preflight(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config_path")
    parser.add_argument("--csv_path")
    parser.add_argument("--checkpoint_dirs")
    parser.add_argument("--checkpoint_root")
    parser.add_argument("--output_dir")
    args, _ = parser.parse_known_args(argv)
    config = inference_config(existing_path(args.config_path, "--config_path"))
    check_wan_assets(config.get("generator_name", config.get("model_name", "Wan2.2-TI2V-5B")))
    existing_path(args.csv_path, "--csv_path")
    if args.checkpoint_dirs:
        for directory in args.checkpoint_dirs.split(","):
            existing_path(Path(directory) / "model.pt", "--checkpoint_dirs model.pt")
    elif args.checkpoint_root:
        directory = existing_path(args.checkpoint_root, "--checkpoint_root", "dir")
        if not any(directory.glob("checkpoint_model_*/model.pt")):
            raise AssetError("--checkpoint_root has no checkpoint_model_*/model.pt.")
    else:
        raise AssetError("Supply --checkpoint_dirs or --checkpoint_root.")
    if not args.output_dir:
        raise AssetError("Supply --output_dir explicitly for evaluation.")
    return config
