"""Run DIDO video training, inference and data preparation. --check verifies assets on CPU."""

import argparse
import os
from pathlib import Path
import sys

from video_runtime import (
    AssetError, FORMAL_CONFIGS, ROOT, check_dmd_recipe, check_training_assets, check_wan_assets,
    cli_error, data_preflight, env_path, existing_path, inference_config, load_config,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="FT or DMD through torchrun, in the foreground")
    infer = sub.add_parser("infer", help="Single video with the matching formal config")
    data = sub.add_parser("data", help="Export or build a normalized DINOv3 cache")
    for child in (train, infer, data):
        child.add_argument("--dataset", choices=("libero", "robotwin"), required=True)
        child.add_argument("--check", action="store_true", help="Validate inputs without importing torch or launching work")
    for child in (train, infer):
        child.add_argument("--stage", choices=("ft", "dmd"), required=True)
        child.add_argument("--config", help="Explicit alternative config (formal run config is the default)")
    train.add_argument("--gpus", type=int, default=int(os.environ.get("GPUS", "1")), help="Processes on this node; does not change saved batch size")
    train.add_argument("--nodes", type=int, default=int(os.environ.get("NNODES", "1")))
    train.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", "0")))
    train.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    train.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29500")))
    train.add_argument("--enable-wandb", action="store_true")
    infer.add_argument("--checkpoint", help="Defaults to DIDO_<DATASET>_<STAGE>_CKPT")
    infer.add_argument("--image", required=True)
    infer.add_argument("--prompt", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--seed", type=int, default=43)
    data.add_argument("--action", choices=("export", "cache"), required=True)
    data.add_argument("--output-dir", required=True)
    args, extra = parser.parse_known_args()
    if extra and args.command == "infer":
        parser.error("Unrecognized inference arguments")
    try:
        command = build_command(args, extra)
    except AssetError as exc:
        cli_error(exc)
    if args.check:
        print(f"{args.command} asset preflight passed; no training/inference/data processing was run.")
        return
    # The process remains attached to the caller's terminal; no nohup, tmux or worker daemon.
    os.execv(sys.executable, [sys.executable] + command)


def build_command(args, extra):
    dataset = args.dataset.upper()
    if args.command == "train":
        if args.gpus < 1 or args.nodes < 1 or not 0 <= args.node_rank < args.nodes:
            raise AssetError("Invalid torchrun process/node counts.")
        config_path = str(existing_path(args.config or ROOT / FORMAL_CONFIGS[(args.dataset, args.stage)], "config"))
        config = load_config(config_path)
        # Training-specific override validation is handled by the direct entry.
        if extra:
            allowed = argparse.ArgumentParser(add_help=False)
            for key in ("data_path", "object_dino_cache_root", "init_all_dmd_models_from_ckpt", "logdir", "max_steps"):
                allowed.add_argument("--" + key)
            allowed.add_argument("--wandb-save-dir")
            for key in ("no_save", "no_visualize", "debug"):
                allowed.add_argument("--" + key, action="store_true", default=None)
            allowed.add_argument("--disable-wandb", action="store_true", default=None)
            overrides, unknown = allowed.parse_known_args(extra)
            if unknown:
                raise AssetError("Unknown training override; see the direct training entry's --help.")
            for key, value in vars(overrides).items():
                if value is not None:
                    config[key] = int(value) if key == "max_steps" else value
        if args.stage == "dmd":
            check_dmd_recipe(config)
        check_training_assets(config)
        if args.enable_wandb and not os.environ.get("WANDB_API_KEY"):
            raise AssetError("--enable-wandb requires WANDB_API_KEY.")
        entry = "train_robot_finetune.py" if args.stage == "ft" else "train.py"
        return [
            "-m", "torch.distributed.run", f"--nproc_per_node={args.gpus}",
            f"--nnodes={args.nodes}", f"--node_rank={args.node_rank}",
            f"--master_addr={args.master_addr}", f"--master_port={args.master_port}",
            str(ROOT / entry), "--config_path", config_path,
        ] + (["--enable-wandb"] if args.enable_wandb else ["--disable-wandb"]) + extra
    if args.command == "infer":
        config_path = str(existing_path(args.config or ROOT / FORMAL_CONFIGS[(args.dataset, args.stage)], "config"))
        config = inference_config(config_path)
        check_wan_assets(config.get("generator_name", config.get("model_name", "Wan2.2-TI2V-5B")))
        checkpoint = existing_path(args.checkpoint or os.environ.get(f"DIDO_{dataset}_{args.stage.upper()}_CKPT"), "inference checkpoint")
        image = existing_path(args.image, "--image")
        return [str(ROOT / "wan2.2_fewstep.py"), "--config_path", config_path,
                "--checkpoint_path", str(checkpoint), "--image", str(image),
                "--prompt", args.prompt, "--output_path", str(Path(args.output).expanduser().resolve()),
                "--seed", str(args.seed)]
    if args.action == "export":
        script = "export_object_gripper_v2_full.py" if args.dataset == "libero" else "export_robotwin_turbo_dataset.py"
        flags = ["--data-root", str(env_path(f"DIDO_{dataset}_DATA_ROOT", "dir"))]
    else:
        script = "build_object_gripper_v2_dinov3_cache.py" if args.dataset == "libero" else "build_object_gripper_v2_dinov3_cache_sharded.py"
        flags = ["--csv", str(env_path(f"DIDO_{dataset}_CSV"))]
        if "--merge-only" not in extra:
            flags += ["--annotation-root", str(env_path(f"DIDO_{dataset}_ANNOTATIONS", "dir")),
                      "--model-path", str(env_path("DIDO_DINOV3_MODEL", "dir"))]
    flags += ["--output-dir", str(Path(args.output_dir).expanduser().resolve())] + extra
    flags = data_preflight(script, flags)
    return [str(ROOT / "scripts/robot" / script)] + flags


if __name__ == "__main__":
    main()
