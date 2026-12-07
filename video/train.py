import argparse
import os
from video_runtime import AssetError, check_training_assets, cli_error, configure_logging, load_config, check_dmd_recipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true", default=None)
    parser.add_argument("--no_visualize", action="store_true", default=None)
    parser.add_argument("--logdir", type=str, default=None, help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default=None, help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--enable-wandb", action="store_true", help="Opt in using WANDB_* environment variables")
    parser.add_argument("--check-assets", action="store_true", help="CPU-only preflight; do not start training")
    parser.add_argument("--data_path", type=str, default=None, help="Path to the dataset")
    parser.add_argument("--object_dino_cache_root", type=str, default=None, help="Optional packed object DINO cache root")
    parser.add_argument("--init_all_dmd_models_from_ckpt", type=str, default=None, help="Optional DMD generator/score init checkpoint")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional max training steps override")
    parser.add_argument("--debug", action="store_true", default=None, help="Run in debug mode, no saving or visualization")

    args = parser.parse_args()

    config = load_config(args.config_path)
    for field in ("no_save", "no_visualize", "debug"):
        config.setdefault(field, False)

    # get the filename of config_path
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    for field in ("logdir", "data_path", "no_save", "no_visualize", "debug"):
        value = getattr(args, field)
        if value is not None:
            config[field] = value
    if args.object_dino_cache_root is not None:
        config.object_dino_cache_root = args.object_dino_cache_root
    if args.init_all_dmd_models_from_ckpt is not None:
        config.init_all_dmd_models_from_ckpt = args.init_all_dmd_models_from_ckpt
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    try:
        check_dmd_recipe(config)
        check_training_assets(config, distributed=not args.check_assets)
        configure_logging(config, enabled=args.enable_wandb and not args.disable_wandb)
    except AssetError as exc:
        cli_error(exc)
    if args.wandb_save_dir:
        config.wandb_save_dir = args.wandb_save_dir
    if args.check_assets:
        print("Training asset preflight passed; GPU execution was not tested.")
        return

    import wandb
    from trainer.wan22_distillation import Trainer

    trainer = Trainer(config)
    trainer.train()

    wandb.finish()


if __name__ == "__main__":
    main()
