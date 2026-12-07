from video_runtime import check_dmd_recipe, logging_config, existing_path
import gc
import logging

from utils.dataset import ODERegressionCSVDataset, cycle, OffsetDistributedSampler
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import (
    set_seed,
    merge_dict_list
)
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from model.dmd import DMD
import torch
import wandb
import time
import os


class Trainer:
    @staticmethod
    def _clean_state_dict(state_dict):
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

    def _load_clean_state_dict(self, checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        return self._clean_state_dict(state_dict)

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
            result = self.model.generator.load_state_dict(state_dict, strict=False)
            unexpected = [key for key in result.unexpected_keys if not self._is_object_aware_key(key)]
            missing = [key for key in result.missing_keys if not self._is_object_aware_key(key)]
            if unexpected or missing:
                raise RuntimeError(
                    "Unexpected generator checkpoint mismatch while loading object-aware DMD generator: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            if self.is_main_process and (result.missing_keys or result.unexpected_keys):
                print(
                    "Loaded DMD generator with object-aware checkpoint mismatch allowed: "
                    f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
                )
            return
        self.model.generator.load_state_dict(state_dict, strict=True)

    def _load_score_state_dict(self, module: torch.nn.Module, state_dict: dict, module_name: str) -> None:
        result = module.load_state_dict(state_dict, strict=False)
        unexpected = [key for key in result.unexpected_keys if not self._is_object_aware_key(key)]
        missing = list(result.missing_keys)
        if unexpected or missing:
            raise RuntimeError(
                f"Unexpected {module_name} checkpoint mismatch: missing={missing}, unexpected={unexpected}"
            )
        if self.is_main_process and result.unexpected_keys:
            print(f"Loaded {module_name} while ignoring object-aware keys: {result.unexpected_keys}")

    def __init__(self, config):
        check_dmd_recipe(config)
        self.config = config
        self.step = 0
        self._debug_last_time = time.time()

        def _debug_log(message: str) -> None:
            if getattr(config, "debug", False):
                rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else "na"
                now = time.time()
                delta = now - self._debug_last_time
                self._debug_last_time = now
                print(f"[DEBUG][rank{rank}][+{delta:.2f}s] {message}", flush=True)

        self._debug_log = _debug_log

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self._debug_log("before launch_distributed_job")
        launch_distributed_job()
        self._debug_log("after launch_distributed_job")
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=os.environ.get("WANDB_API_KEY"))
            wandb.init(
                config=logging_config(config),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        self._debug_log(f"before model init: distribution_loss={config.distribution_loss}")
        self.model = DMD(config, device=self.device)
        self._debug_log("after model init")
        self._init_object_dino_teacher()

        # Resume Training from Latest Checkpoint
        pretrained_ckpt_path, self.step = self.load(self.output_path)
        if pretrained_ckpt_path is not None:
            if self.is_main_process:
                print(f"Loading checkpoint from {pretrained_ckpt_path} at step {self.step}")
            state_dict = torch.load(pretrained_ckpt_path, map_location="cpu")
            self._load_generator_state_dict(state_dict["generator"])
            self._load_score_state_dict(self.model.fake_score, state_dict["critic"], "fake_score")

        init_all_dmd_models_from_ckpt = getattr(config, "init_all_dmd_models_from_ckpt", None)
        if pretrained_ckpt_path is None and init_all_dmd_models_from_ckpt:
            if self.is_main_process:
                print(f"Initializing generator/real_score/fake_score from {init_all_dmd_models_from_ckpt}")
            state_dict = self._load_clean_state_dict(init_all_dmd_models_from_ckpt)
            self._load_generator_state_dict(state_dict)
            self._load_score_state_dict(self.model.real_score, state_dict, "real_score")
            self._load_score_state_dict(self.model.fake_score, state_dict, "fake_score")
            del state_dict
        elif pretrained_ckpt_path is None and getattr(config, "generator_ckpt", False):
            if self.is_main_process:
                print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = self._load_clean_state_dict(config.generator_ckpt)
            self._load_generator_state_dict(state_dict)
            del state_dict

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()
        self._debug_log("after fake_score_state_dict_cpu snapshot")

        self._debug_log("before fsdp_wrap(generator)")
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )
        self._debug_log("after fsdp_wrap(generator)")

        self._debug_log("before fsdp_wrap(real_score)")
        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy
        )
        self._debug_log("after fsdp_wrap(real_score)")

        self._debug_log("before fsdp_wrap(fake_score)")
        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy
        )
        self._debug_log("after fsdp_wrap(fake_score)")

        self._debug_log("before fsdp_wrap(text_encoder)")
        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )
        self._debug_log("after fsdp_wrap(text_encoder)")

        self._debug_log("before moving VAE to device")
        self.model.vae = self.model.vae.to(
            device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)
        self._debug_log("after moving VAE to device")

        self._debug_log("before generator optimizer init")
        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )
        self._debug_log("after generator optimizer init")

        self._debug_log("before critic optimizer init")
        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )
        self._debug_log("after critic optimizer init")
        self.lr_warmup_steps = int(getattr(config, "lr_warmup_steps", 0) or 0)
        self.base_generator_lr = config.lr
        self.base_critic_lr = config.lr_critic if hasattr(config, "lr_critic") else config.lr

        # Step 3: Initialize the dataloader
        self._debug_log("before dataset init")
        dataset = ODERegressionCSVDataset(
            config.data_path, 
            max_pair=int(1e8), 
            num_frames=config.num_frames,
            h=config.h,
            w=config.w,
            object_aware=bool(getattr(config, "object_aware", False)),
            object_aware_version=str(getattr(config, "object_aware_version", "v1_frame0_cache")),
            object_gripper_annotation_root=getattr(config, "object_gripper_annotation_root", None),
            object_dino_cache_root=getattr(config, "object_dino_cache_root", None),
            object_bbox_layout=str(getattr(config, "object_bbox_layout", "libero_left_half")),
        )
        self._debug_log("after dataset init")
            
        self._debug_log("before sampler init")
        sampler = OffsetDistributedSampler(
            dataset,
            initial_step=self.step,
            gpu_num=self.world_size,
            shuffle=False,
            drop_last=True,
        )
        self._debug_log("after sampler init")
        self._debug_log("before dataloader init")
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8,
            drop_last=True)
        self._debug_log("after dataloader init")

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        self.ema_weight = config.get("ema_weight", -1.0)
        self.ema_start_step = config.get("ema_start_step", 0)
        self.generator_ema = None
        if (self.ema_weight > 0.0) and (self.step >= self.ema_start_step):
            print(f"Setting up EMA with weight {self.ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)
            
            # Load EMA state dict if available in checkpoint
            if pretrained_ckpt_path is not None:
                checkpoint_state_dict = torch.load(pretrained_ckpt_path, map_location="cpu")
                if "generator_ema" in checkpoint_state_dict:
                    print("Loading generator_ema from checkpoint")
                    self.generator_ema.load_state_dict(checkpoint_state_dict["generator_ema"])
                else:
                    print("No generator_ema found in checkpoint, starting fresh EMA")

        # Let's delete EMA params for early steps to save some computes at training and inference
        # if self.step < config.ema_start_step:
        #     self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None
        self._debug_log("trainer init complete")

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

    def _set_optimizer_lr(self):
        if self.lr_warmup_steps <= 0:
            return
        lr_scale = min(1.0, float(self.step + 1) / float(self.lr_warmup_steps))
        generator_lr = self.base_generator_lr * lr_scale
        critic_lr = self.base_critic_lr * lr_scale
        for param_group in self.generator_optimizer.param_groups:
            param_group["lr"] = generator_lr
        for param_group in self.critic_optimizer.param_groups:
            param_group["lr"] = critic_lr

    def load(self, out_path):
        # 1. 找到最新的checkpoint文件夹（按步数排序）
        if not os.path.exists(out_path):
            return None, 0
        ckpt_folders = [f for f in os.listdir(out_path) if f.startswith("checkpoint_model_")]
        if not ckpt_folders:
            return None, 0
        # 提取步数
        def extract_step(folder_name):
            import re
            match = re.search(r"checkpoint_model_(\d+)", folder_name)
            return int(match.group(1)) if match else -1
        ckpt_folders.sort(key=extract_step)
        latest_ckpt_folder = ckpt_folders[-1]

        # 2. 读取model.pt和步数
        model_path = os.path.join(out_path, latest_ckpt_folder, "model.pt")
        step = extract_step(latest_ckpt_folder)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_path} not found")
        return model_path, step
    
    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
                "generator_ema": self.generator_ema.state_dict(),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def fwdbwd_one_step(self, batch, train_generator):
        self.model.eval()  # prevent any randomness (e.g. dropout)
        self._debug_log(f"fwdbwd_one_step start train_generator={train_generator}")

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        video_tensor = batch["video"].to(device=self.device, dtype=self.dtype)
        self._debug_log(f"batch moved to device; video_shape={tuple(video_tensor.shape)}")
        self._debug_log(
            f"batch alignment: video_batch={video_tensor.shape[0]}, "
            f"prompt_batch={len(text_prompts)}, prompts_type={type(text_prompts).__name__}"
        )
        if getattr(self.config, "debug", False):
            sample_idx = batch.get("sample_idx")
            dataset_name = batch.get("dataset_name")
            episode_index = batch.get("episode_index")
            start_step = batch.get("start_step")

            def _head(value, max_items=4):
                if value is None:
                    return None
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().tolist()
                elif not isinstance(value, (list, tuple)):
                    value = [value]
                return value[:max_items]

            prompt_lens = [len(p) for p in text_prompts]
            self._debug_log(
                "batch meta: "
                f"sample_idx={_head(sample_idx)}, "
                f"dataset_name={_head(dataset_name)}, "
                f"episode_index={_head(episode_index)}, "
                f"start_step={_head(start_step)}, "
                f"prompt_len_minmax=({min(prompt_lens)}, {max(prompt_lens)})"
            )
        roi_mask = batch.get("roi_mask")
        if roi_mask is not None:
            roi_mask = roi_mask.to(device=self.device, dtype=self.dtype)
        object_bbox = batch.get("object_bbox")
        object_dino_tokens = batch.get("object_dino_tokens")
        object_bbox_traj = batch.get("object_bbox_traj")
        gripper_bbox_traj = batch.get("gripper_bbox_traj")
        object_bbox_xyxy_final = batch.get("object_bbox_xyxy_final")
        first_frame = video_tensor[:, :, :1, :, :]
        self._debug_log("before encode first frame")
        wan22_image_latent = self.model.vae.encode_to_latent(first_frame) # torch.Size([1, 1, 48, 44, 80])
        self._debug_log(f"after encode first frame; latent_shape={tuple(wan22_image_latent.shape)}")
        clean_latent = None
        image_latent = None

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            self._debug_log("before conditional text encoder")
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)
            self._debug_log("after conditional text encoder")

            if not getattr(self, "unconditional_dict", None):
                self._debug_log("before unconditional text encoder")
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
                self._debug_log("after unconditional text encoder")
            else:
                unconditional_dict = self.unconditional_dict

            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0)
                clip_fea = self.model.image_encoder(img)
                y = self.model.vae.run_vae_encoder(img)
            else:
                clip_fea = None
                y = None

            if train_generator and float(getattr(self.config, "lambda_roi_mse", 0.0) or 0.0) > 0:
                self._debug_log("before encode full video for roi mse")
                clean_latent = self.model.vae.encode_to_latent(video_tensor).to(self.dtype)
                self._debug_log(f"after encode full video for roi mse; latent_shape={tuple(clean_latent.shape)}")

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            if (
                bool(getattr(self.config, "object_aware", False))
                and str(getattr(self.config, "object_aware_version", "v1_frame0_cache")) == "v2_densebbox"
                and object_dino_tokens is None
            ):
                object_dino_tokens = self._compute_v2_dino_targets(
                    video_tensor=video_tensor,
                    object_bbox_xyxy_final=object_bbox_xyxy_final,
                )
            self._debug_log("before generator_loss")
            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None,
                clip_fea=clip_fea,
                y=y,
                wan22_image_latent=wan22_image_latent,
                roi_mask=roi_mask,
                object_bbox=object_bbox,
                object_dino_tokens=object_dino_tokens,
                object_bbox_traj=object_bbox_traj,
                gripper_bbox_traj=gripper_bbox_traj,
                global_step=self.step,
            )
            self._debug_log("after generator_loss")

            torch.cuda.empty_cache()

            self._debug_log("before generator backward")
            generator_loss.backward()
            self._debug_log("after generator backward")
            generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None,
            clip_fea=clip_fea,
            y=y,
            wan22_image_latent=wan22_image_latent,
            roi_mask=roi_mask,
        )
        self._debug_log("after critic_loss")

        self._debug_log("before critic backward")
        critic_loss.backward()
        self._debug_log("after critic backward")
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        return critic_log_dict

    def generate_video(self, pipeline, prompts, image=None):
        batch_size = len(prompts)
        latent_shape = list(self.config.image_or_video_shape[1:])
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)

            # Encode the input image as the first latent
            initial_latent = pipeline.vae.encode_to_latent(image).to(device="cuda", dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames - 1, *latent_shape[1:]],
                device="cuda",
                dtype=self.dtype
            )
        else:
            initial_latent = None
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames, *latent_shape[1:]],
                device="cuda",
                dtype=self.dtype
            )

        video, _ = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=True,
            initial_latent=initial_latent
        )
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        return current_video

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
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0
            self._set_optimizer_lr()

            # Train the generator
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
                extras_list = []
                self._debug_log("before next(self.dataloader) for generator")
                batch = next(self.dataloader)
                self._debug_log("after next(self.dataloader) for generator")
                self._debug_log("before fwdbwd_one_step(generator)")
                extra = self.fwdbwd_one_step(batch, True)
                self._debug_log("after fwdbwd_one_step(generator)")
                extras_list.append(extra)
                generator_log_dict = merge_dict_list(extras_list)
                if not self.config.debug:
                    self.generator_optimizer.step()
                    if self.generator_ema is not None:
                        self.generator_ema.update(self.model.generator)

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            extras_list = []
            self._debug_log("before next(self.dataloader) for critic")
            batch = next(self.dataloader)
            self._debug_log("after next(self.dataloader) for critic")
            self._debug_log("before fwdbwd_one_step(critic)")
            extra = self.fwdbwd_one_step(batch, False)
            self._debug_log("after fwdbwd_one_step(critic)")
            extras_list.append(extra)
            critic_log_dict = merge_dict_list(extras_list)
            if not self.config.debug:
                self.critic_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.ema_start_step) and \
                    (self.generator_ema is None) and (self.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )
                    for key in (
                        "roi_mse_loss",
                        "roi_mse_enabled",
                        "roi_mask_mean",
                        "lambda_roi_mse",
                        "roi_dmd_enabled",
                        "roi_dmd_mask_mean",
                        "roi_dmd_background_weight",
                        "roi_dmd_foreground_weight",
                        "object_loss_enabled",
                        "loss_object",
                        "loss_object_bbox",
                        "loss_object_bbox_weighted",
                        "loss_object_bbox_smooth_l1",
                        "loss_object_bbox_giou",
                        "loss_object_dino",
                        "loss_object_dino_weighted",
                        "object_loss_warmup_scale_dmd",
                        "lambda_bbox_dmd_effective",
                        "lambda_dino_dmd_effective",
                        "loss_object_v2",
                        "loss_object_v2_object_bbox",
                        "loss_object_v2_object_bbox_smooth_l1",
                        "loss_object_v2_object_bbox_giou",
                        "loss_object_v2_gripper_bbox",
                        "loss_object_v2_gripper_bbox_smooth_l1",
                        "loss_object_v2_gripper_bbox_giou",
                        "loss_object_v2_dino",
                        "loss_object_v2_dino_weighted",
                        "lambda_object_bbox_dmd_effective",
                        "lambda_gripper_bbox_dmd_effective",
                        "lambda_dino_v2_dmd_effective",
                    ):
                        if key in generator_log_dict:
                            value = generator_log_dict[key]
                            wandb_loss_dict[key] = value.mean().item() if isinstance(value, torch.Tensor) else float(value)

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )
                wandb_loss_dict.update(
                    {
                        "generator_lr": self.generator_optimizer.param_groups[0]["lr"],
                        "critic_lr": self.critic_optimizer.param_groups[0]["lr"],
                    }
                )

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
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
