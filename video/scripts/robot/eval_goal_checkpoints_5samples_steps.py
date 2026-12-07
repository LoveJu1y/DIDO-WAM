import argparse
import csv
import gc
import json
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from video_runtime import AssetError, cli_error, evaluation_preflight, inference_config, resolve_csv_path

if __name__ == "__main__" and "--help" not in sys.argv and "-h" not in sys.argv:
    try:
        evaluation_preflight()
    except AssetError as exc:
        cli_error(exc)
    if "--check-assets" in sys.argv:
        print("Evaluation asset preflight passed; GPU execution was not tested.")
        raise SystemExit(0)

import cv2
import torch
import torchvision.transforms.functional as TF
from diffusers.utils import export_to_video
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

from pipeline import Wan22FewstepInferencePipeline
from utils.dataset import masks_like


def _unwrap_state_dict(state_dict):
    if isinstance(state_dict, dict):
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "generator" in state_dict:
            state_dict = state_dict["generator"]
        elif "model" in state_dict:
            state_dict = state_dict["model"]
    return {
        key.replace("_fsdp_wrapped_module.", "")
        .replace("_checkpoint_wrapped_module.", "")
        .replace("_orig_mod.", ""): value
        for key, value in state_dict.items()
    }


def _read_samples(csv_path, num_samples, random_samples=False, seed=43):
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "id": row["id"],
                    "prompt": row["text"],
                    "video_path": resolve_csv_path(row["video_path"], csv_path),
                }
            )
    if random_samples:
        random.Random(seed).shuffle(rows)
    return rows[:num_samples]


def _extract_first_frame(video_path, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"failed to read first frame from {video_path}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    Image.fromarray(frame).save(output_path)


def _load_generator(pipe, checkpoint_dir):
    state_dict = torch.load(Path(checkpoint_dir) / "model.pt", map_location="cpu")
    state_dict = _unwrap_state_dict(state_dict)
    missing, unexpected = pipe.generator.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint load mismatch for {checkpoint_dir}: "
            f"missing={len(missing)} first={missing[:10]} "
            f"unexpected={len(unexpected)} first={unexpected[:10]}"
        )


class Wan22FewstepStepVideoPipeline(Wan22FewstepInferencePipeline):
    def inference_with_intermediates(self, noise, text_prompts, wan22_image_latent=None):
        conditional_dict = self.text_encoder(text_prompts=text_prompts)
        noisy_image_or_video = noise
        step_videos = []

        if wan22_image_latent is not None:
            _, mask2_list = masks_like(noisy_image_or_video, zero=True)
            mask2 = torch.stack(mask2_list, dim=0)
            noisy_image_or_video = (1.0 - mask2) * wan22_image_latent + mask2 * noisy_image_or_video
            noisy_image_or_video = noisy_image_or_video.to(noise.device, dtype=noise.dtype)
        else:
            _, mask2_list = masks_like(noisy_image_or_video, zero=False)
            mask2 = torch.stack(mask2_list, dim=0)

        for index, current_timestep in tqdm(
            enumerate(self.denoising_step_list),
            total=len(self.denoising_step_list),
            desc="Denoising Steps",
            unit="step",
        ):
            wan22_input_timestep = self.generator.build_wan22_timestep(
                mask2=mask2,
                timestep=torch.tensor([current_timestep.item()], device=noise.device, dtype=noise.dtype),
            )

            use_object_tokens = bool(getattr(self.generator.model, "object_aware", False))
            object_aware_version = str(getattr(self.generator.model, "object_aware_version", "v1_frame0_cache"))
            generator_output = self.generator(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=conditional_dict,
                timestep=torch.ones(noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                return_object_outputs=use_object_tokens,
                object_prefix_current_frame_only=use_object_tokens and object_aware_version == "v2_densebbox",
            )
            if use_object_tokens:
                _, pred_image_or_video, _ = generator_output
            else:
                _, pred_image_or_video = generator_output

            decoded = self.vae.decode_to_pixel(pred_image_or_video)
            decoded = (decoded * 0.5 + 0.5).clamp(0, 1)
            step_videos.append(decoded.detach().cpu())

            if index < len(self.denoising_step_list) - 1:
                next_timestep = self.denoising_step_list[index + 1] * torch.ones(
                    noise.shape[:2], dtype=torch.long, device=noise.device
                )
                noisy_image_or_video = self.scheduler.add_noise(
                    pred_image_or_video.flatten(0, 1),
                    torch.randn_like(pred_image_or_video.flatten(0, 1)),
                    next_timestep.flatten(0, 1),
                ).unflatten(0, noise.shape[:2])
                if wan22_image_latent is not None:
                    noisy_image_or_video = (1.0 - mask2) * wan22_image_latent + mask2 * noisy_image_or_video
                    noisy_image_or_video = noisy_image_or_video.to(noise.device, dtype=noise.dtype)

        return step_videos[-1], step_videos


def _to_video_np(video_tensor):
    return video_tensor[0].permute(0, 2, 3, 1).numpy()


def _parse_save_steps(save_steps, num_steps):
    if save_steps.lower() in {"all", "*"}:
        return set(range(1, num_steps + 1))
    selected = set()
    for item in save_steps.split(","):
        item = item.strip()
        if not item:
            continue
        step = int(item)
        if step < 1 or step > num_steps:
            raise ValueError(f"save step {step} out of range [1, {num_steps}]")
        selected.add(step)
    if not selected:
        raise ValueError("`--save_steps` must select at least one step or be `all`")
    return selected


def _parse_checkpoint_dirs(checkpoint_root, checkpoint_dirs):
    if checkpoint_dirs:
        dirs = [Path(item.strip()) for item in checkpoint_dirs.split(",") if item.strip()]
        if not dirs:
            raise ValueError("`--checkpoint_dirs` was provided but no checkpoint directories were parsed")
        missing = [str(path) for path in dirs if not (path / "model.pt").exists()]
        if missing:
            raise FileNotFoundError(f"checkpoint directories missing model.pt: {missing}")
        return [str(path) for path in dirs]

    checkpoints = sorted(Path(checkpoint_root).glob("checkpoint_model_*/model.pt"))
    checkpoint_dirs = [str(p.parent) for p in checkpoints]
    if not checkpoint_dirs:
        raise RuntimeError(f"no checkpoints found under {checkpoint_root}")
    return checkpoint_dirs


def _validate_args_against_config(args):
    config = inference_config(args.config_path)
    expected = {
        "num_frames": int(config.num_frames),
        "h": int(config.h),
        "w": int(config.w),
    }
    actual = {
        "num_frames": int(args.num_frames),
        "h": int(args.h),
        "w": int(args.w),
    }
    mismatches = [f"{key}: cli={actual[key]} config={expected[key]}" for key in expected if actual[key] != expected[key]]
    if mismatches:
        raise ValueError(
            "Eval resolution/frame args do not match config. "
            "Pass matching --num_frames/--h/--w or update the launch script. "
            + "; ".join(mismatches)
        )

    expected_latent_shape = [
        1,
        (actual["num_frames"] - 1) // 4 + 1,
        48,
        actual["h"] // 16,
        actual["w"] // 16,
    ]
    config_latent_shape = [int(x) for x in config.image_or_video_shape]
    if config_latent_shape != expected_latent_shape:
        raise ValueError(
            "Config image_or_video_shape does not match eval args: "
            f"config={config_latent_shape} expected={expected_latent_shape}"
        )


def _run_worker(worker_id, gpu_id, checkpoints, indexed_samples, args):
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(False)
    time.sleep(worker_id * args.load_stagger_seconds)

    config = inference_config(args.config_path)
    for ckpt in checkpoints:
        ckpt = Path(ckpt)
        ckpt_name = ckpt.name.replace("checkpoint_model_", "ckpt_")
        print(f"[worker {worker_id} gpu {gpu_id}] loading {ckpt}", flush=True)
        pipe = Wan22FewstepStepVideoPipeline(config)
        _load_generator(pipe, ckpt)
        pipe = pipe.to(device=device, dtype=torch.bfloat16)
        step_timesteps = [int(x) for x in pipe.denoising_step_list.cpu().tolist()]
        save_steps = _parse_save_steps(args.save_steps, len(step_timesteps))

        for sample_index, sample in indexed_samples:
            out_dir = Path(args.output_dir) / ckpt_name
            out_dir.mkdir(parents=True, exist_ok=True)
            sample_stem = f"sample{sample_index:02d}_{sample['id']}"
            final_path = out_dir / f"{sample_stem}_final.mp4"
            step_paths = [
                out_dir / f"{sample_stem}_step{idx:02d}_t{step_t}.mp4"
                for idx, step_t in enumerate(step_timesteps, start=1)
                if idx in save_steps
            ]
            if final_path.exists() and final_path.stat().st_size > 0 and all(
                p.exists() and p.stat().st_size > 0 for p in step_paths
            ):
                print(f"[worker {worker_id} gpu {gpu_id}] skip existing {sample_stem}", flush=True)
                continue

            image = Image.open(sample["first_frame"]).convert("RGB")
            image = image.resize((args.w, args.h), Image.LANCZOS)
            image_tensor = (
                TF.to_tensor(image)
                .sub_(0.5)
                .div_(0.5)
                .to(device)
                .unsqueeze(1)
                .to(dtype=torch.bfloat16)
            )
            wan22_image_latent = pipe.vae.encode_to_latent(image_tensor.unsqueeze(0)).to(device=device, dtype=torch.bfloat16)
            generator = torch.Generator(device=device).manual_seed(args.seed + sample_index)
            noise = torch.randn(
                1,
                (args.num_frames - 1) // 4 + 1,
                48,
                args.h // 16,
                args.w // 16,
                generator=generator,
                dtype=torch.bfloat16,
                device=device,
            )

            final_video, step_videos = pipe.inference_with_intermediates(
                noise=noise,
                text_prompts=[sample["prompt"]],
                wan22_image_latent=wan22_image_latent,
            )

            meta = {
                "checkpoint": str(ckpt),
                "sample_index": sample_index,
                "id": sample["id"],
                "prompt": sample["prompt"],
                "video_path": sample["video_path"],
                "first_frame": sample["first_frame"],
                "config_path": args.config_path,
                "num_frames": args.num_frames,
                "height": args.h,
                "width": args.w,
                "fps": args.fps,
                "seed": args.seed + sample_index,
                "denoising_step_list": step_timesteps,
                "saved_steps": sorted(save_steps),
            }
            with open(out_dir / f"{sample_stem}_meta.json", "w") as f:
                json.dump(meta, f, indent=2)

            export_to_video(_to_video_np(final_video), str(final_path), fps=args.fps)
            for idx, (step_t, step_video) in enumerate(zip(step_timesteps, step_videos), start=1):
                if idx not in save_steps:
                    continue
                step_path = out_dir / f"{sample_stem}_step{idx:02d}_t{step_t}.mp4"
                export_to_video(_to_video_np(step_video), str(step_path), fps=args.fps)
            print(f"[worker {worker_id} gpu {gpu_id}] wrote {sample_stem}", flush=True)

        del pipe
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_root", default=None)
    parser.add_argument("--checkpoint_dirs", default="", help="Comma-separated checkpoint directories to evaluate. If set, checkpoint_root scanning is skipped.")
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--h", type=int, default=None)
    parser.add_argument("--w", type=int, default=None)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--random_samples", action="store_true", help="Shuffle CSV rows with --seed before taking --num_samples.")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--load_stagger_seconds", type=int, default=0)
    parser.add_argument(
        "--parallelize_samples",
        action="store_true",
        help="Evaluate one checkpoint by distributing samples across all selected GPUs.",
    )
    parser.add_argument("--save_steps", default="all", help="Comma-separated denoise step indices to export, e.g. `1`, `4`, `1,4`, or `all`.")
    args = parser.parse_args()
    config = inference_config(args.config_path)
    for field in ("num_frames", "h", "w"):
        if getattr(args, field) is None:
            setattr(args, field, int(config[field]))
    _validate_args_against_config(args)

    output_dir = Path(args.output_dir)
    input_dir = output_dir / "inputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = _read_samples(
        args.csv_path,
        args.num_samples,
        random_samples=args.random_samples,
        seed=args.seed,
    )
    for sample in samples:
        first_frame = input_dir / f"{sample['id']}_first.png"
        _extract_first_frame(sample["video_path"], first_frame)
        sample["first_frame"] = str(first_frame)

    with open(output_dir / "samples.json", "w") as f:
        json.dump(samples, f, indent=2)

    checkpoint_dirs = _parse_checkpoint_dirs(args.checkpoint_root, args.checkpoint_dirs)

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if not gpus:
        raise ValueError("`--gpus` must select at least one GPU")

    indexed_samples = list(enumerate(samples))
    if args.parallelize_samples:
        if len(checkpoint_dirs) != 1:
            raise ValueError("`--parallelize_samples` requires exactly one checkpoint")
        worker_inputs = []
        sample_chunks = [indexed_samples[index::len(gpus)] for index in range(len(gpus))]
        for gpu_id, sample_chunk in zip(gpus, sample_chunks):
            if sample_chunk:
                worker_inputs.append((gpu_id, checkpoint_dirs, sample_chunk))
    else:
        checkpoint_chunks = [[] for _ in gpus]
        for index, ckpt in enumerate(checkpoint_dirs):
            checkpoint_chunks[index % len(gpus)].append(ckpt)
        worker_inputs = [
            (gpu_id, checkpoint_chunk, indexed_samples)
            for gpu_id, checkpoint_chunk in zip(gpus, checkpoint_chunks)
            if checkpoint_chunk
        ]

    print(
        f"[eval-steps] samples={len(samples)} checkpoints={len(checkpoint_dirs)} "
        f"gpus={gpus} parallelize_samples={args.parallelize_samples}",
        flush=True,
    )
    ctx = get_context("spawn")
    processes = []
    for worker_id, (gpu_id, checkpoint_chunk, sample_chunk) in enumerate(worker_inputs):
        p = ctx.Process(
            target=_run_worker,
            args=(worker_id, gpu_id, checkpoint_chunk, sample_chunk, args),
        )
        p.start()
        processes.append(p)

    failed = []
    for p in processes:
        p.join()
        if p.exitcode != 0:
            failed.append(p.exitcode)
    if failed:
        raise SystemExit(f"workers failed: {failed}")
    print(f"[eval-steps] done: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
