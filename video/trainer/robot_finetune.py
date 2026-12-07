from video_runtime import logging_config, existing_path
import gc
import logging
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf

from utils.dataset import ODERegressionCSVDataset, OffsetDistributedSampler, cycle, masks_like
from utils.distributed import EMA_FSDP, fsdp_state_dict, fsdp_wrap, launch_distributed_job
from utils.misc import merge_dict_list, set_seed
from utils.wan_wrapper import Wan2_2_VAEWrapper, WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from model.object_aware import compute_object_aware_loss, compute_object_gripper_v2_loss


class RobotTurboComponents:
    """Minimal component bundle for generator-only Turbo finetuning."""

    def __init__(self, config, device):
        self.generator_name = getattr(config, "generator_name", "Wan2.2-TI2V-5B")
        is_causal = getattr(config, "generator_type", "bidirectional") == "causal"

        self.generator = WanDiffusionWrapper(
            **getattr(config, "model_kwargs", {}),
            model_name=self.generator_name,
            is_causal=is_causal,
        )
        self.generator.model.requires_grad_(True)

        self.text_encoder = WanTextEncoder(model_name=self.generator_name)
        self.text_encoder.requires_grad_(False)

        if "2.2" in self.generator_name:
            self.vae = Wan2_2_VAEWrapper()
        else:
            self.vae = WanVAEWrapper(model_name=self.generator_name)
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)


class RobotTurboFinetuneTrainer:
    """Minimal, isolated trainer for robot-domain Turbo finetuning.

    Design intent:
    - isolate the robot finetune path from the downloaded trainer entrypoint
    - keep only the generator-side training loop
    - preserve the existing Turbo/FSDP/bootstrap mechanics
    - use supervised latent MSE for DIDO video finetuning
    """

    def __init__(self, config):
        self.config = config
        self.step = 0
        self.unconditional_dict = None
        self._debug_last_time = time.time()

        def _debug_log(message: str) -> None:
            if getattr(config, "debug", False):
                rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else "na"
                now = time.time()
                delta = now - self._debug_last_time
                self._debug_last_time = now
                print(f"[DEBUG][rank{rank}][+{delta:.2f}s] {message}", flush=True)

        self._debug_log = _debug_log

        self._init_runtime()
        self._init_model()
        self._init_data()
        self._init_ema()
        self.previous_time = None

    @property
    def generator(self):
        return self.components.generator

    @generator.setter
    def generator(self, value):
        self.components.generator = value

    @property
    def text_encoder(self):
        return self.components.text_encoder

    @text_encoder.setter
    def text_encoder(self, value):
        self.components.text_encoder = value

    @property
    def vae(self):
        return self.components.vae

    @vae.setter
    def vae(self, value):
        self.components.vae = value

    @property
    def scheduler(self):
        return self.components.scheduler

    def _init_runtime(self):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self._debug_log("before launch_distributed_job")
        launch_distributed_job()
        self._debug_log("after launch_distributed_job")

        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.cuda.current_device()
        self.dtype = torch.bfloat16 if self.config.mixed_precision else torch.float32
        self.is_main_process = global_rank == 0
        self.disable_wandb = self.config.disable_wandb

        if self.config.seed == 0:
            random_seed = torch.randint(0, 10_000_000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            self.config.seed = random_seed.item()
        set_seed(self.config.seed + global_rank)

        self.output_path = self.config.logdir
        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=self.config.wandb_host, key=os.environ.get("WANDB_API_KEY"))
            wandb.init(
                config=logging_config(self.config),
                name=self.config.config_name,
                mode="online",
                entity=self.config.wandb_entity,
                project=self.config.wandb_project,
                dir=self.config.wandb_save_dir,
            )

    def _init_model(self):
        self._debug_log("before robot turbo component init")
        self.components = RobotTurboComponents(self.config, self.device)
        self._debug_log("after robot turbo component init")

        gradient_checkpointing = bool(getattr(self.config, "gradient_checkpointing", False))
        if hasattr(self.generator.model, "_set_gradient_checkpointing"):
            self.generator.model._set_gradient_checkpointing(self.generator.model, value=gradient_checkpointing)
        if gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        pretrained_ckpt_path, self.step = self.load(self.output_path)
        if pretrained_ckpt_path is not None:
            if self.is_main_process:
                print(f"Loading finetune checkpoint from {pretrained_ckpt_path} at step {self.step}")
            state_dict = torch.load(pretrained_ckpt_path, map_location="cpu")
            self._load_generator_state_dict(state_dict["generator"])
        elif getattr(self.config, "generator_ckpt", False):
            if self.is_main_process:
                print(f"Loading pretrained Turbo generator from {self.config.generator_ckpt}")
            state_dict = torch.load(self.config.generator_ckpt, map_location="cpu")
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            elif "generator" in state_dict:
                state_dict = state_dict["generator"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            state_dict = {
                key.replace("_fsdp_wrapped_module.", "")
                .replace("_checkpoint_wrapped_module.", "")
                .replace("_orig_mod.", ""): value
                for key, value in state_dict.items()
            }
            self._load_generator_state_dict(state_dict)

        self.text_encoder.eval()
        self.text_encoder.requires_grad_(False)
        self.generator.train()
        self.generator.requires_grad_(True)

        self.training_step_list = self._build_training_step_list()

        self.generator = fsdp_wrap(
            self.generator,
            sharding_strategy=self.config.sharding_strategy,
            mixed_precision=self.config.mixed_precision,
            wrap_strategy=self.config.generator_fsdp_wrap_strategy,
        )
        self.text_encoder = fsdp_wrap(
            self.text_encoder,
            sharding_strategy=self.config.sharding_strategy,
            mixed_precision=self.config.mixed_precision,
            wrap_strategy=self.config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(self.config, "text_encoder_cpu_offload", False),
        )
        self.vae = self.vae.to(device=self.device, dtype=self.dtype)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.generator.parameters() if param.requires_grad],
            lr=self.config.lr,
            betas=(self.config.beta1, self.config.beta2),
            weight_decay=self.config.weight_decay,
        )
        self.lr_warmup_steps = int(getattr(self.config, "lr_warmup_steps", 0) or 0)
        self.base_generator_lr = self.config.lr
        self.max_grad_norm_generator = getattr(self.config, "max_grad_norm_generator", 10.0)
        self._init_object_dino_teacher()

    @staticmethod
    def _is_object_aware_key(key: str) -> bool:
        return (
            key.startswith("model.object_tokens")
            or key.startswith("model.object_bbox_head.")
            or key.startswith("model.object_dino_proj.")
            or key.startswith("model.object_traj_head.")
            or key.startswith("model.gripper_traj_head.")
        )

    def _load_generator_state_dict(self, state_dict: dict) -> None:
        if bool(getattr(self.config, "object_aware", False)):
            result = self.generator.load_state_dict(state_dict, strict=False)
            unexpected = [key for key in result.unexpected_keys if not self._is_object_aware_key(key)]
            missing = [key for key in result.missing_keys if not self._is_object_aware_key(key)]
            if unexpected or missing:
                raise RuntimeError(
                    "Unexpected generator checkpoint mismatch while loading object-aware model: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            if self.is_main_process:
                print(f"Loaded generator with object-aware missing keys allowed: {result.missing_keys}")
            return
        self.generator.load_state_dict(state_dict, strict=True)

    def _unwrap_generator(self):
        return self.generator.module if hasattr(self.generator, "module") else self.generator

    def _build_training_step_list(self):
        step_list = torch.tensor(self.config.denoising_step_list, dtype=torch.float32)
        if step_list.numel() == 0:
            raise ValueError("`denoising_step_list` must not be empty for robot finetuning.")

        if getattr(self.config, "warp_denoising_step", False):
            scheduler_timesteps = self.scheduler.timesteps.detach().cpu()
            scheduler_timesteps = torch.cat(
                (scheduler_timesteps, torch.tensor([0], dtype=scheduler_timesteps.dtype)),
                dim=0,
            )
            step_list = scheduler_timesteps[1000 - step_list.cpu().to(torch.long)]
        return step_list.to(device=self.device, dtype=torch.float32)

    def _init_object_dino_teacher(self) -> None:
        self.object_dino_teacher = None
        self.object_dino_teacher_layers = tuple(
            int(layer) for layer in getattr(self.config, "object_dino_teacher_layers", (3, 6, 9, 12))
        )
        if not bool(getattr(self.config, "object_dino_supervision", False)):
            return
        if str(getattr(self.config, "object_aware_version", "v1_frame0_cache")) != "v2_densebbox":
            return
        if getattr(self.config, "object_dino_cache_root", None):
            if self.is_main_process:
                print(f"Using packed object DINO cache from {self.config.object_dino_cache_root}", flush=True)
            return

        from transformers import Dinov2Model

        model_path = str(existing_path(getattr(self.config, "object_dino_model_path", None) or os.environ.get("DIDO_DINOV2_MODEL"), "DIDO_DINOV2_MODEL", "dir"))
        teacher = Dinov2Model.from_pretrained(model_path)
        teacher.eval()
        teacher.requires_grad_(False)
        self.object_dino_teacher = teacher.to(device=self.device, dtype=torch.float32)
        if self.is_main_process:
            print(
                "Loaded V2 DINO teacher "
                f"from {model_path}, layers={self.object_dino_teacher_layers}",
                flush=True,
            )

    def _sample_training_timestep(self, batch_size: int, num_latent_frames: int) -> torch.Tensor:
        sampling_probs = getattr(self.config, "timestep_sampling_probs", None)
        if sampling_probs is None:
            step_indices = torch.randint(
                low=0,
                high=self.training_step_list.numel(),
                size=(batch_size,),
                device=self.device,
                dtype=torch.long,
            )
        else:
            sampling_probs = torch.as_tensor(sampling_probs, device=self.device, dtype=torch.float32)
            if sampling_probs.numel() != self.training_step_list.numel():
                raise ValueError(
                    "`timestep_sampling_probs` must have the same length as `denoising_step_list`: "
                    f"got {sampling_probs.numel()} vs {self.training_step_list.numel()}"
                )
            prob_sum = sampling_probs.sum()
            if not torch.isfinite(prob_sum) or prob_sum <= 0:
                raise ValueError("`timestep_sampling_probs` must contain finite positive weights.")
            sampling_probs = sampling_probs / prob_sum
            step_indices = torch.multinomial(sampling_probs, batch_size, replacement=True)

        sampled_steps = self.training_step_list.index_select(0, step_indices)
        return sampled_steps.unsqueeze(1).repeat(1, num_latent_frames).to(dtype=self.dtype)

    def _init_data(self):
        self._debug_log("before dataset init")
        dataset = ODERegressionCSVDataset(
            self.config.data_path,
            max_pair=int(1e8),
            num_frames=self.config.num_frames,
            h=self.config.h,
            w=self.config.w,
            object_aware=bool(getattr(self.config, "object_aware", False)),
            object_aware_version=str(getattr(self.config, "object_aware_version", "v1_frame0_cache")),
            object_gripper_annotation_root=getattr(self.config, "object_gripper_annotation_root", None),
            object_dino_cache_root=getattr(self.config, "object_dino_cache_root", None),
            object_bbox_layout=str(getattr(self.config, "object_bbox_layout", "libero_left_half")),
        )
        self._debug_log("after dataset init")

        sampler = OffsetDistributedSampler(
            dataset,
            initial_step=self.step,
            gpu_num=self.world_size,
            shuffle=False,
            drop_last=True,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            sampler=sampler,
            num_workers=8,
            drop_last=True,
        )
        if self.is_main_process:
            print(f"DATASET SIZE {len(dataset)}")
        self.dataloader = cycle(dataloader)

    def _init_ema(self):
        self.ema_weight = self.config.get("ema_weight", -1.0)
        self.ema_start_step = self.config.get("ema_start_step", 0)
        self.generator_ema = None
        if (self.ema_weight > 0.0) and (self.step >= self.ema_start_step):
            self.generator_ema = EMA_FSDP(self.generator, decay=self.ema_weight)

    def _set_optimizer_lr(self):
        if self.lr_warmup_steps <= 0:
            return
        lr_scale = min(1.0, float(self.step + 1) / float(self.lr_warmup_steps))
        generator_lr = self.base_generator_lr * lr_scale
        for param_group in self.generator_optimizer.param_groups:
            param_group["lr"] = generator_lr

    def load(self, out_path):
        if not os.path.exists(out_path):
            return None, 0
        ckpt_folders = [f for f in os.listdir(out_path) if f.startswith("checkpoint_model_")]
        if not ckpt_folders:
            return None, 0

        def extract_step(folder_name):
            import re
            match = re.search(r"checkpoint_model_(\d+)", folder_name)
            return int(match.group(1)) if match else -1

        ckpt_folders.sort(key=extract_step)
        latest_ckpt_folder = ckpt_folders[-1]
        model_path = os.path.join(out_path, latest_ckpt_folder, "model.pt")
        step = extract_step(latest_ckpt_folder)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_path} not found")
        return model_path, step

    def save(self):
        print("Start gathering distributed generator states...")
        generator_state_dict = fsdp_state_dict(self.generator)
        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step) and (self.generator_ema is not None):
            state_dict = {
                "generator": generator_state_dict,
                "generator_ema": self.generator_ema.state_dict(),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
            }

        if self.is_main_process:
            save_dir = os.path.join(self.output_path, f"checkpoint_model_{self.step:06d}")
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "model.pt")
            torch.save(state_dict, save_path)
            print("Model saved to", save_path)

    def _prepare_conditioning(self, batch, batch_size):
        text_prompts = batch["prompts"]
        with torch.no_grad():
            conditional_dict = self.text_encoder(text_prompts=text_prompts)
            if self.unconditional_dict is None:
                unconditional_dict = self.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size
                )
                self.unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
        return text_prompts, conditional_dict, self.unconditional_dict

    def _build_wan22_noisy_latents(
        self,
        clean_latents: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, latent_frames = clean_latents.shape[:2]
        noisy_latents = self.scheduler.add_noise(
            clean_latents.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, (batch_size, latent_frames))

        first_frame_latents = clean_latents[:, :1]
        _, mask2_list = masks_like(noisy_latents, zero=True)
        mask2 = torch.stack(mask2_list, dim=0).to(device=self.device, dtype=noisy_latents.dtype)
        noisy_latents = (1.0 - mask2) * first_frame_latents + mask2 * noisy_latents

        wan22_input_timestep = self._unwrap_generator().build_wan22_timestep(
            mask2, timestep[:, 0].to(self.dtype)
        )
        return noisy_latents, first_frame_latents, wan22_input_timestep, mask2

    def _prepare_roi_latent_mask(
        self,
        roi_mask: torch.Tensor | None,
        latent_frames: int,
        latent_h: int,
        latent_w: int,
    ) -> torch.Tensor | None:
        if roi_mask is None:
            return None
        if roi_mask.ndim != 4:
            raise ValueError(f"Expected roi_mask to be 4D [B,T,H,W], got shape {tuple(roi_mask.shape)}")

        roi_mask = roi_mask.to(device=self.device, dtype=torch.float32)
        roi_mask = F.interpolate(
            roi_mask.unsqueeze(1),
            size=(latent_frames, latent_h, latent_w),
            mode="trilinear",
            align_corners=False,
        ).squeeze(1)
        roi_mask = (roi_mask > 0).to(dtype=torch.float32)

        dilate = int(getattr(self.config, "roi_mask_dilate", 0) or 0)
        if dilate > 0:
            kernel_size = 2 * dilate + 1
            mask_shape = roi_mask.shape[:2]
            roi_mask = F.max_pool2d(
                roi_mask.flatten(0, 1).unsqueeze(1),
                kernel_size=kernel_size,
                stride=1,
                padding=dilate,
            ).squeeze(1).unflatten(0, mask_shape)

        return roi_mask

    def _object_loss_warmup_scale(self) -> float:
        warmup_steps = int(getattr(self.config, "object_loss_warmup_steps", 0) or 0)
        if warmup_steps <= 0:
            return 1.0
        return min(float(self.step) / float(warmup_steps), 1.0)

    def _compute_v1_object_loss(
        self,
        object_outputs: dict,
        object_bbox: torch.Tensor | None,
        object_dino_tokens: torch.Tensor | None,
        warmup_scale: float,
    ) -> tuple[torch.Tensor, dict]:
        if object_bbox is None or object_dino_tokens is None:
            raise ValueError("V1 object-aware training requires `object_bbox` and `object_dino_tokens` in batch")
        lambda_bbox = float(getattr(self.config, "lambda_bbox_ft", 0.1)) * warmup_scale
        lambda_dino = float(getattr(self.config, "lambda_dino_ft", 0.05)) * warmup_scale
        object_loss, object_log = compute_object_aware_loss(
            object_outputs=object_outputs,
            target_bbox=object_bbox.to(device=self.device),
            target_dino_tokens=object_dino_tokens.to(device=self.device),
            lambda_bbox=lambda_bbox,
            lambda_dino=lambda_dino,
            lambda_giou=float(getattr(self.config, "lambda_bbox_giou", 1.0)),
        )
        object_log["lambda_bbox_ft_effective"] = lambda_bbox
        object_log["lambda_dino_ft_effective"] = lambda_dino
        return object_loss, object_log

    def _compute_v2_object_loss(
        self,
        object_outputs: dict,
        object_bbox_traj: torch.Tensor | None,
        gripper_bbox_traj: torch.Tensor | None,
        object_dino_tokens: torch.Tensor | None,
        warmup_scale: float,
    ) -> tuple[torch.Tensor, dict]:
        if object_bbox_traj is None or gripper_bbox_traj is None:
            raise ValueError("V2 object-aware training requires `object_bbox_traj` and `gripper_bbox_traj` in batch")
        lambda_object_bbox = float(getattr(self.config, "lambda_object_bbox_ft", 0.05)) * warmup_scale
        lambda_gripper_bbox = float(getattr(self.config, "lambda_gripper_bbox_ft", 0.05)) * warmup_scale
        lambda_dino = float(getattr(self.config, "lambda_dino_v2_ft", 0.0)) * warmup_scale
        if object_dino_tokens is None:
            lambda_dino = 0.0
        object_loss, object_log = compute_object_gripper_v2_loss(
            object_outputs=object_outputs,
            target_object_bbox_traj=object_bbox_traj.to(device=self.device),
            target_gripper_bbox_traj=gripper_bbox_traj.to(device=self.device),
            target_dino_tokens=object_dino_tokens.to(device=self.device) if object_dino_tokens is not None else None,
            lambda_object_bbox=lambda_object_bbox,
            lambda_gripper_bbox=lambda_gripper_bbox,
            lambda_bbox_giou=float(getattr(self.config, "lambda_bbox_giou", 0.5)),
            lambda_dino=lambda_dino,
        )
        object_log["lambda_object_bbox_ft_effective"] = lambda_object_bbox
        object_log["lambda_gripper_bbox_ft_effective"] = lambda_gripper_bbox
        object_log["lambda_dino_v2_ft_effective"] = lambda_dino
        return object_loss, object_log

    def _compute_object_loss(
        self,
        object_outputs: dict,
        object_bbox: torch.Tensor | None = None,
        object_dino_tokens: torch.Tensor | None = None,
        object_bbox_traj: torch.Tensor | None = None,
        gripper_bbox_traj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        warmup_scale = self._object_loss_warmup_scale()
        if str(getattr(self.config, "object_aware_version", "v1_frame0_cache")) == "v2_densebbox":
            object_loss, object_log = self._compute_v2_object_loss(
                object_outputs=object_outputs,
                object_bbox_traj=object_bbox_traj,
                gripper_bbox_traj=gripper_bbox_traj,
                object_dino_tokens=object_dino_tokens,
                warmup_scale=warmup_scale,
            )
        else:
            object_loss, object_log = self._compute_v1_object_loss(
                object_outputs=object_outputs,
                object_bbox=object_bbox,
                object_dino_tokens=object_dino_tokens,
                warmup_scale=warmup_scale,
            )
        object_log["object_loss_warmup_scale"] = warmup_scale
        return object_loss, object_log

    def _crop_object_dino_inputs(
        self,
        video_tensor: torch.Tensor,
        object_bbox_xyxy_final: torch.Tensor,
    ) -> torch.Tensor:
        frame_index = int(getattr(self.config, "object_dino_frame_index", 0) or 0)
        if video_tensor.ndim != 5:
            raise ValueError(f"Expected video_tensor [B,C,T,H,W], got {tuple(video_tensor.shape)}")
        if object_bbox_xyxy_final is None:
            raise ValueError("V2 DINO supervision requires `object_bbox_xyxy_final` in batch")
        if object_bbox_xyxy_final.ndim != 3 or object_bbox_xyxy_final.shape[-1] != 4:
            raise ValueError(f"Expected object_bbox_xyxy_final [B,T,4], got {tuple(object_bbox_xyxy_final.shape)}")

        batch_size, _, num_frames, height, width = video_tensor.shape
        if frame_index < 0 or frame_index >= num_frames:
            raise ValueError(f"object_dino_frame_index={frame_index} outside num_frames={num_frames}")

        frames = ((video_tensor[:, :, frame_index].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        boxes = object_bbox_xyxy_final[:, frame_index].to(device=frames.device, dtype=torch.float32).clamp(0.0, 1.0)
        crops = []
        for sample_index in range(batch_size):
            x1, y1, x2, y2 = boxes[sample_index].tolist()
            left = int(torch.floor(torch.tensor(x1 * width)).item())
            top = int(torch.floor(torch.tensor(y1 * height)).item())
            right = int(torch.ceil(torch.tensor(x2 * width)).item())
            bottom = int(torch.ceil(torch.tensor(y2 * height)).item())
            left = max(0, min(left, width - 1))
            top = max(0, min(top, height - 1))
            right = max(left + 1, min(right, width))
            bottom = max(top + 1, min(bottom, height))
            crop = frames[sample_index:sample_index + 1, :, top:bottom, left:right]
            crop = F.interpolate(crop, size=(56, 56), mode="bilinear", align_corners=False)
            crops.append(crop.squeeze(0))
        crops = torch.stack(crops, dim=0)
        mean = crops.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = crops.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (crops - mean) / std

    @torch.no_grad()
    def _compute_v2_dino_targets(
        self,
        video_tensor: torch.Tensor,
        object_bbox_xyxy_final: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.object_dino_teacher is None:
            return None
        crops = self._crop_object_dino_inputs(video_tensor, object_bbox_xyxy_final)
        outputs = self.object_dino_teacher(pixel_values=crops, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        target_layers = []
        for layer in self.object_dino_teacher_layers:
            if layer < 0 or layer >= len(hidden_states):
                raise ValueError(f"DINO teacher layer {layer} outside hidden_states length {len(hidden_states)}")
            tokens = hidden_states[layer][:, 1:, :]
            if tokens.shape[1:] != (16, 768):
                raise ValueError(f"Expected DINO tokens [B,16,768] at layer {layer}, got {tuple(tokens.shape)}")
            target_layers.append(tokens.detach())
        return torch.stack(target_layers, dim=1)

    def _compute_supervised_mse_loss(
        self,
        video_tensor: torch.Tensor,
        conditional_dict: dict,
        roi_mask: torch.Tensor | None = None,
        object_bbox: torch.Tensor | None = None,
        object_dino_tokens: torch.Tensor | None = None,
        object_bbox_traj: torch.Tensor | None = None,
        gripper_bbox_traj: torch.Tensor | None = None,
        object_bbox_xyxy_final: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        clean_latents = self.vae.encode_to_latent(video_tensor)
        if clean_latents.ndim != 5:
            raise ValueError(
                f"Expected encoded latents to be 5D [B,T,C,H,W], got shape {tuple(clean_latents.shape)}"
            )

        batch_size, latent_frames = clean_latents.shape[:2]
        expected_frames = int(self.config.image_or_video_shape[1])
        if latent_frames != expected_frames:
            raise ValueError(
                f"Latent frame count mismatch: encoded={latent_frames}, config.image_or_video_shape[1]={expected_frames}"
            )

        timestep = self._sample_training_timestep(batch_size=batch_size, num_latent_frames=latent_frames)
        noise = torch.randn_like(clean_latents)
        noisy_latents, first_frame_latents, wan22_input_timestep, mask2 = self._build_wan22_noisy_latents(
            clean_latents=clean_latents,
            noise=noise,
            timestep=timestep,
        )

        target = self.scheduler.training_target(clean_latents, noise, timestep)
        use_object_aware = bool(getattr(self.config, "object_aware", False))
        use_v2_object_aware = (
            use_object_aware
            and str(getattr(self.config, "object_aware_version", "v1_frame0_cache")) == "v2_densebbox"
        )
        generator_output = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=first_frame_latents,
            return_object_outputs=use_object_aware,
            object_prefix_current_frame_only=use_v2_object_aware,
        )
        if use_object_aware:
            flow_pred, pred_x0, object_outputs = generator_output
        else:
            flow_pred, pred_x0 = generator_output
            object_outputs = None

        flow_pred = flow_pred[:, 1:]
        target = target[:, 1:]
        pred_x0 = pred_x0[:, 1:]
        clean_latents_noctx = clean_latents[:, 1:]
        timestep_noctx = timestep[:, 1:]

        mse = F.mse_loss(flow_pred.float(), target.float(), reduction="none")
        timestep_weight = self.scheduler.training_weight(timestep_noctx).unflatten(0, mse.shape[:2])
        use_roi_loss = bool(getattr(self.config, "use_roi_loss", False)) and roi_mask is not None

        roi_mask_mean = 0.0
        if use_roi_loss:
            roi_latent_mask = self._prepare_roi_latent_mask(
                roi_mask=roi_mask,
                latent_frames=latent_frames,
                latent_h=clean_latents.shape[-2],
                latent_w=clean_latents.shape[-1],
            )
            roi_latent_mask = roi_latent_mask[:, 1:].unsqueeze(2)
            roi_mask_mean = float(roi_latent_mask.detach().float().mean().item())
            if hasattr(self.config, "roi_background_weight") or hasattr(self.config, "roi_foreground_weight"):
                background_weight = float(getattr(self.config, "roi_background_weight", 1.0))
                foreground_weight = float(getattr(self.config, "roi_foreground_weight", 1.0))
                roi_weight = background_weight * (1.0 - roi_latent_mask) + foreground_weight * roi_latent_mask
            else:
                foreground_weight = 1.0 + float(getattr(self.config, "roi_loss_weight", 1.0))
                roi_weight = 1.0 + float(getattr(self.config, "roi_loss_weight", 1.0)) * roi_latent_mask
            total_weight = timestep_weight[:, :, None, None, None].float() * roi_weight.float()
            loss_total = (mse * total_weight).sum() / total_weight.expand_as(mse).sum().clamp_min(1e-6)
        else:
            loss_per_token = mse.mean(dim=(2, 3, 4))
            loss_total = (loss_per_token * timestep_weight).mean()
        video_loss = loss_total

        object_log = {}
        if use_object_aware:
            if use_v2_object_aware and object_dino_tokens is None:
                object_dino_tokens = self._compute_v2_dino_targets(
                    video_tensor=video_tensor,
                    object_bbox_xyxy_final=object_bbox_xyxy_final,
                )
            object_loss, object_log = self._compute_object_loss(
                object_outputs=object_outputs,
                object_bbox=object_bbox,
                object_dino_tokens=object_dino_tokens,
                object_bbox_traj=object_bbox_traj,
                gripper_bbox_traj=gripper_bbox_traj,
            )
            loss_total = loss_total + object_loss

        log_dict = {
            "loss_video": float(video_loss.detach().item()),
            "sampled_timestep_mean": float(timestep[:, 0].float().mean().item()),
            "sampled_timestep_min": float(timestep[:, 0].float().min().item()),
            "sampled_timestep_max": float(timestep[:, 0].float().max().item()),
            "roi_loss_enabled": float(use_roi_loss),
            "roi_mask_mean": roi_mask_mean,
            "roi_loss_weight": float(getattr(self.config, "roi_loss_weight", 0.0)) if use_roi_loss else 0.0,
            "roi_background_weight": float(getattr(self.config, "roi_background_weight", 1.0)) if use_roi_loss else 0.0,
            "roi_foreground_weight": float(getattr(self.config, "roi_foreground_weight", foreground_weight)) if use_roi_loss else 0.0,
            "x0_pred": pred_x0.detach(),
            "x0": clean_latents_noctx.detach(),
        }
        if use_object_aware:
            log_dict["object_loss_enabled"] = 1.0
            for key, value in object_log.items():
                log_dict[key] = value
        else:
            log_dict["object_loss_enabled"] = 0.0
        return loss_total, log_dict

    def _compute_training_loss(self, batch):
        """Compute supervised latent MSE on the four-step Turbo schedule."""
        self.generator.train()
        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        text_prompts = batch["prompts"]
        video_tensor = batch["video"].to(device=self.device, dtype=self.dtype)
        batch_size = len(text_prompts)

        _, conditional_dict, _ = self._prepare_conditioning(batch, batch_size)
        roi_mask = batch.get("roi_mask")
        if roi_mask is not None:
            roi_mask = roi_mask.to(device=self.device)
        object_bbox = batch.get("object_bbox")
        object_dino_tokens = batch.get("object_dino_tokens")
        object_bbox_traj = batch.get("object_bbox_traj")
        gripper_bbox_traj = batch.get("gripper_bbox_traj")
        object_bbox_xyxy_final = batch.get("object_bbox_xyxy_final")
        return self._compute_supervised_mse_loss(
            video_tensor=video_tensor,
            conditional_dict=conditional_dict,
            roi_mask=roi_mask,
            object_bbox=object_bbox,
            object_dino_tokens=object_dino_tokens,
            object_bbox_traj=object_bbox_traj,
            gripper_bbox_traj=gripper_bbox_traj,
            object_bbox_xyxy_final=object_bbox_xyxy_final,
        )

    def train(self):
        start_step = self.step
        max_steps = getattr(self.config, "max_steps", None)

        while True:
            if max_steps is not None and self.step >= max_steps:
                if (not self.config.no_save) and self.is_main_process:
                    print(f"Reached max_steps={max_steps}, saving final checkpoint...")
                if not self.config.no_save:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                break

            if self.is_main_process:
                print(f"training step {self.step} ...")

            self._set_optimizer_lr()
            self.generator_optimizer.zero_grad(set_to_none=True)

            extras_list = []
            batch = next(self.dataloader)
            loss, log_dict = self._compute_training_loss(batch)
            loss.backward()
            generator_grad_norm = self.generator.clip_grad_norm_(self.max_grad_norm_generator)

            log_dict.update({
                "generator_loss": loss,
                "generator_grad_norm": generator_grad_norm,
            })
            extras_list.append(log_dict)
            generator_log_dict = merge_dict_list(extras_list)

            if not self.config.debug:
                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.generator)

            self.step += 1
            if (self.step >= self.ema_start_step) and (self.generator_ema is None) and (self.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.generator, decay=self.ema_weight)

            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            if self.is_main_process:
                wandb_loss_dict = {
                    "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                    "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                    "generator_lr": self.generator_optimizer.param_groups[0]["lr"],
                }
                for key in (
                    "loss_video",
                    "sampled_timestep_mean",
                    "sampled_timestep_min",
                    "sampled_timestep_max",
                    "roi_loss_enabled",
                    "roi_mask_mean",
                    "roi_loss_weight",
                    "roi_background_weight",
                    "roi_foreground_weight",
                    "object_loss_enabled",
                    "loss_object",
                    "loss_object_bbox",
                    "loss_object_bbox_weighted",
                    "loss_object_bbox_smooth_l1",
                    "loss_object_bbox_giou",
                    "loss_object_dino",
                    "loss_object_dino_weighted",
                    "loss_object_v2",
                    "loss_object_v2_object_bbox",
                    "loss_object_v2_object_bbox_smooth_l1",
                    "loss_object_v2_object_bbox_giou",
                    "loss_object_v2_gripper_bbox",
                    "loss_object_v2_gripper_bbox_smooth_l1",
                    "loss_object_v2_gripper_bbox_giou",
                    "loss_object_v2_dino",
                    "loss_object_v2_dino_weighted",
                    "object_loss_warmup_scale",
                    "lambda_bbox_ft_effective",
                    "lambda_dino_ft_effective",
                    "lambda_object_bbox_ft_effective",
                    "lambda_gripper_bbox_ft_effective",
                    "lambda_dino_v2_ft_effective",
                ):
                    if key in generator_log_dict:
                        value = generator_log_dict[key]
                        wandb_loss_dict[key] = value.mean().item() if isinstance(value, torch.Tensor) else float(value)
                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)

            if self.step % self.config.gc_interval == 0:
                if self.is_main_process:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time
