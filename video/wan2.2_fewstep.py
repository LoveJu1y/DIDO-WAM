"""Foreground Wan22 inference with CPU-only asset preflight."""

import argparse
from pathlib import Path

from video_runtime import AssetError, check_wan_assets, cli_error, existing_path, inference_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", required=True)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--checkpoint_folder", help="Directory containing model.pt")
    checkpoint.add_argument("--checkpoint_path", help="Generator checkpoint file")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--image", default=None)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--h", type=int, default=None)
    parser.add_argument("--w", type=int, default=None)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--check-assets", action="store_true")
    args = parser.parse_args()
    try:
        config = inference_config(args.config_path)
        args.h = args.h if args.h is not None else int(config.get("h", 704))
        args.w = args.w if args.w is not None else int(config.get("w", 1280))
        args.num_frames = args.num_frames if args.num_frames is not None else int(config.get("num_frames", 121))
        if args.num_frames < 1 or args.num_frames % 4 != 1 or min(args.h, args.w) < 16 or args.h % 16 or args.w % 16:
            raise AssetError("Frames must be 4n+1; positive height/width must be multiples of 16.")
        check_wan_assets(config.get("generator_name", config.get("model_name", "Wan2.2-TI2V-5B")))
        checkpoint_path = existing_path(
            args.checkpoint_path or Path(args.checkpoint_folder) / "model.pt", "inference checkpoint")
        if args.image:
            existing_path(args.image, "--image")
    except AssetError as exc:
        cli_error(exc)
    if args.check_assets:
        print("Inference asset preflight passed; GPU execution was not tested.")
        return

    import torch
    import torchvision.transforms.functional as TF
    from diffusers.utils import export_to_video
    from PIL import Image
    from pipeline import Wan22FewstepInferencePipeline

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(False)
    pipe = Wan22FewstepInferencePipeline(config)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if "generator" in state_dict:
        state_dict = state_dict["generator"]
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("_fsdp_wrapped_module.", "")
        new_key = new_key.replace("_checkpoint_wrapped_module.", "")
        new_key = new_key.replace("_orig_mod.", "")
        new_state_dict[new_key] = value
    missing, unexpected = pipe.generator.load_state_dict(new_state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError("Checkpoint architecture does not match the inference config; missing or unexpected parameters.")
    pipe = pipe.to(device="cuda", dtype=torch.bfloat16)
    Path(args.output_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    if args.image is not None:
        img = Image.open(args.image).convert("RGB")
        img = img.resize((args.w, args.h), Image.LANCZOS)
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to("cuda").unsqueeze(1).to(dtype=torch.bfloat16)
        wan22_image_latent = pipe.vae.encode_to_latent(img.unsqueeze(0))
    else:
        wan22_image_latent = None
    video = (
        pipe.inference(
            noise=torch.randn(
                1, (args.num_frames - 1) // 4 + 1, 48, args.h // 16, args.w // 16,
                generator=torch.Generator(device="cuda").manual_seed(args.seed),
                dtype=torch.bfloat16, device="cuda",
            ),
            text_prompts=[args.prompt],
            wan22_image_latent=wan22_image_latent,
        )[0].permute(0, 2, 3, 1).cpu().numpy()
    )
    export_to_video(video, str(Path(args.output_path).expanduser()), fps=24)


if __name__ == "__main__":
    main()
