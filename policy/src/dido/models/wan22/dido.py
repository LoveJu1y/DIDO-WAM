from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from dido.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class DIDO(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_bbox: float = 0.0,
        loss_lambda_dino: float = 0.0,
        loss_lambda_bbox_giou: float = 0.0,
        loss_lambda_object_bbox_v2: float = 0.0,
        loss_lambda_gripper_bbox_v2: float = 0.0,
        loss_lambda_dino_v2: float = 0.0,
        object_dino_online: bool = False,
        object_dino_model_path: str | None = None,
        object_dino_teacher_layers: Sequence[int] = (6, 12, 18, 24),
        object_dino_crop_size: int = 64,
        object_dino_bbox_expand: float = 1.25,
        object_dino_token_layernorm: bool = True,
        object_loss_warmup_steps: int = 0,
        require_object_targets: bool = False,
        freeze_action_expert: bool = False,
        action_only_video_context: bool = False,
        action_only_video_loss: bool = False,
        video_condition_mode: str | None = None,
        use_predicted_future_latent_condition: bool = False,
        video_condition_num_inference_steps: int | None = None,
        video_condition_denoising_step_list: Sequence[int] | None = None,
        video_condition_train_num_steps: Sequence[int] | None = None,
        video_condition_sigma_shift: float | None = None,
        video_condition_detach: bool = False,
        mot_video_kv_merge: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_bbox = float(loss_lambda_bbox)
        self.loss_lambda_dino = float(loss_lambda_dino)
        self.loss_lambda_bbox_giou = float(loss_lambda_bbox_giou)
        self.loss_lambda_object_bbox_v2 = float(loss_lambda_object_bbox_v2)
        self.loss_lambda_gripper_bbox_v2 = float(loss_lambda_gripper_bbox_v2)
        self.loss_lambda_dino_v2 = float(loss_lambda_dino_v2)
        self.object_dino_online = bool(object_dino_online)
        self.object_dino_model_path = None if object_dino_model_path is None else str(object_dino_model_path)
        self.object_dino_teacher_layers = tuple(int(layer) for layer in object_dino_teacher_layers)
        self.object_dino_crop_size = int(object_dino_crop_size)
        self.object_dino_bbox_expand = float(object_dino_bbox_expand)
        self.object_dino_token_layernorm = bool(object_dino_token_layernorm)
        self.object_dino_teacher = None
        self.object_dino_num_register_tokens = 0
        self.object_loss_warmup_steps = int(object_loss_warmup_steps)
        self.require_object_targets = bool(require_object_targets)
        self.freeze_action_expert = bool(freeze_action_expert)
        self.action_only_video_context = bool(action_only_video_context)
        self.action_only_video_loss = bool(action_only_video_loss)
        self.use_predicted_future_latent_condition = bool(use_predicted_future_latent_condition)
        self.video_condition_num_inference_steps = (
            None
            if video_condition_num_inference_steps is None
            else int(video_condition_num_inference_steps)
        )
        self.video_condition_denoising_step_list = (
            None
            if video_condition_denoising_step_list is None
            else tuple(int(step) for step in video_condition_denoising_step_list)
        )
        self.video_condition_train_num_steps = (
            None
            if video_condition_train_num_steps is None
            else tuple(int(step) for step in video_condition_train_num_steps)
        )
        self.video_condition_sigma_shift = (
            None
            if video_condition_sigma_shift is None
            else float(video_condition_sigma_shift)
        )
        self.video_condition_detach = bool(video_condition_detach)
        self.mot_video_kv_merge = dict(mot_video_kv_merge or {})
        self.mot_video_kv_merge_enabled = bool(self.mot_video_kv_merge.get("enabled", False))
        self.video_condition_mode = self._resolve_video_condition_mode(
            video_condition_mode=video_condition_mode,
            use_predicted_future_latent_condition=self.use_predicted_future_latent_condition,
        )
        future_condition_modes = {
            "predicted_latent_reencode",
            "predicted_latent_cache",
            "predicted_ft_trajectory_cache",
        }
        self.use_predicted_future_latent_condition = self.video_condition_mode in future_condition_modes
        if self.video_condition_mode in future_condition_modes:
            if self.video_condition_num_inference_steps is None:
                raise ValueError(
                    "`video_condition_num_inference_steps` is required when "
                    f"`video_condition_mode={self.video_condition_mode}`."
                )
            if self.video_condition_num_inference_steps <= 0:
                raise ValueError(
                    "`video_condition_num_inference_steps` must be positive, "
                    f"got {self.video_condition_num_inference_steps}."
                )
        if self.video_condition_mode == "predicted_latent_cache" and self.video_condition_num_inference_steps != 1:
            raise ValueError(
                "`video_condition_mode=predicted_latent_cache` currently requires "
                f"`video_condition_num_inference_steps=1`, got {self.video_condition_num_inference_steps}."
            )
        if self.video_condition_mode == "predicted_ft_trajectory_cache":
            self._validate_ft_trajectory_config()
        self.current_train_step = 0

        self._init_online_object_dino_teacher()
        self.to(self.device)

    @staticmethod
    def _resolve_video_condition_mode(
        *,
        video_condition_mode: str | None,
        use_predicted_future_latent_condition: bool,
    ) -> str:
        allowed_modes = {
            "current_frame",
            "predicted_latent_reencode",
            "predicted_latent_cache",
            "predicted_ft_trajectory_cache",
        }
        if video_condition_mode is None:
            return "predicted_latent_reencode" if use_predicted_future_latent_condition else "current_frame"
        mode = str(video_condition_mode)
        if mode not in allowed_modes:
            raise ValueError(
                f"Unsupported `video_condition_mode={mode}`. "
                f"Expected one of {sorted(allowed_modes)}."
            )
        expected_future = mode in {
            "predicted_latent_reencode",
            "predicted_latent_cache",
            "predicted_ft_trajectory_cache",
        }
        if bool(use_predicted_future_latent_condition) != expected_future:
            raise ValueError(
                "`video_condition_mode` conflicts with `use_predicted_future_latent_condition`: "
                f"mode={mode!r}, use_predicted_future_latent_condition={use_predicted_future_latent_condition}."
            )
        return mode

    def _validate_ft_trajectory_config(self) -> None:
        steps = self.video_condition_denoising_step_list
        train_depths = self.video_condition_train_num_steps
        if not steps:
            raise ValueError(
                "`video_condition_denoising_step_list` is required for "
                "`video_condition_mode=predicted_ft_trajectory_cache`."
            )
        if any(step <= 0 or step > self.infer_video_scheduler.num_train_timesteps for step in steps):
            raise ValueError(
                "`video_condition_denoising_step_list` entries must be in "
                f"[1, {self.infer_video_scheduler.num_train_timesteps}], got {steps}."
            )
        if any(left <= right for left, right in zip(steps, steps[1:])):
            raise ValueError(f"`video_condition_denoising_step_list` must be strictly descending, got {steps}.")
        max_steps = len(steps)
        if self.video_condition_num_inference_steps is None or not 1 <= self.video_condition_num_inference_steps <= max_steps:
            raise ValueError(
                "`video_condition_num_inference_steps` must select a valid fixed inference depth in "
                f"[1, {max_steps}], got {self.video_condition_num_inference_steps}."
            )
        if not train_depths:
            raise ValueError(
                "`video_condition_train_num_steps` is required for "
                "`video_condition_mode=predicted_ft_trajectory_cache`."
            )
        if len(set(train_depths)) != len(train_depths) or any(depth < 1 or depth > max_steps for depth in train_depths):
            raise ValueError(
                "`video_condition_train_num_steps` must contain unique valid trajectory depths, "
                f"got {train_depths} for {max_steps} denoising stages."
            )

    def _ft_trajectory_timesteps(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.video_condition_denoising_step_list is None:
            raise RuntimeError("FT trajectory denoising steps are not configured.")
        nominal = torch.tensor(
            self.video_condition_denoising_step_list,
            device=device,
            dtype=torch.float32,
        )
        u = nominal / float(self.infer_video_scheduler.num_train_timesteps)
        shift = self.infer_video_scheduler.shift if self.video_condition_sigma_shift is None else self.video_condition_sigma_shift
        timesteps = self.infer_video_scheduler._phi(u, float(shift))
        return (timesteps * float(self.infer_video_scheduler.num_train_timesteps)).to(dtype=dtype)

    def _sample_ft_training_depths(self, *, batch_size: int, device: torch.device) -> torch.Tensor:
        if not self.video_condition_train_num_steps:
            raise RuntimeError("FT trajectory training depths are not configured.")
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, got {batch_size}.")
        configured_depths = torch.tensor(
            self.video_condition_train_num_steps,
            dtype=torch.long,
            device=device,
        )
        choices = torch.randint(
            low=0,
            high=configured_depths.numel(),
            size=(batch_size,),
            device=device,
        )
        return configured_depths.index_select(0, choices)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        video_dit_pretrained_path: str | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        skip_action_dit_load_from_pretrain: bool | None = None,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_bbox: float = 0.0,
        loss_lambda_dino: float = 0.0,
        loss_lambda_bbox_giou: float = 0.0,
        loss_lambda_object_bbox_v2: float = 0.0,
        loss_lambda_gripper_bbox_v2: float = 0.0,
        loss_lambda_dino_v2: float = 0.0,
        object_dino_online: bool = False,
        object_dino_model_path: str | None = None,
        object_dino_teacher_layers: Sequence[int] = (6, 12, 18, 24),
        object_dino_crop_size: int = 64,
        object_dino_bbox_expand: float = 1.25,
        object_dino_token_layernorm: bool = True,
        object_loss_warmup_steps: int = 0,
        require_object_targets: bool = False,
        freeze_action_expert: bool = False,
        action_only_video_context: bool = False,
        action_only_video_loss: bool = False,
        video_condition_mode: str | None = None,
        use_predicted_future_latent_condition: bool = False,
        video_condition_num_inference_steps: int | None = None,
        video_condition_denoising_step_list: Sequence[int] | None = None,
        video_condition_train_num_steps: Sequence[int] | None = None,
        video_condition_sigma_shift: float | None = None,
        video_condition_detach: bool = False,
        mot_video_kv_merge: Optional[dict[str, Any]] = None,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for DIDO.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for DIDO.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            dit_override_path=video_dit_pretrained_path,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=(
                bool(skip_dit_load_from_pretrain)
                if skip_action_dit_load_from_pretrain is None
                else bool(skip_action_dit_load_from_pretrain)
            ),
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_bbox=loss_lambda_bbox,
            loss_lambda_dino=loss_lambda_dino,
            loss_lambda_bbox_giou=loss_lambda_bbox_giou,
            loss_lambda_object_bbox_v2=loss_lambda_object_bbox_v2,
            loss_lambda_gripper_bbox_v2=loss_lambda_gripper_bbox_v2,
            loss_lambda_dino_v2=loss_lambda_dino_v2,
            object_dino_online=object_dino_online,
            object_dino_model_path=object_dino_model_path,
            object_dino_teacher_layers=object_dino_teacher_layers,
            object_dino_crop_size=object_dino_crop_size,
            object_dino_bbox_expand=object_dino_bbox_expand,
            object_dino_token_layernorm=object_dino_token_layernorm,
            object_loss_warmup_steps=object_loss_warmup_steps,
            require_object_targets=require_object_targets,
            freeze_action_expert=freeze_action_expert,
            action_only_video_context=action_only_video_context,
            action_only_video_loss=action_only_video_loss,
            video_condition_mode=video_condition_mode,
            use_predicted_future_latent_condition=use_predicted_future_latent_condition,
            video_condition_num_inference_steps=video_condition_num_inference_steps,
            video_condition_denoising_step_list=video_condition_denoising_step_list,
            video_condition_train_num_steps=video_condition_train_num_steps,
            video_condition_sigma_shift=video_condition_sigma_shift,
            video_condition_detach=video_condition_detach,
            mot_video_kv_merge=mot_video_kv_merge,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN"
                if (
                    bool(skip_dit_load_from_pretrain)
                    if skip_action_dit_load_from_pretrain is None
                    else bool(skip_action_dit_load_from_pretrain)
                )
                else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        if self.object_dino_teacher is not None:
            self.object_dino_teacher.to(*args, **kwargs)
        return self

    def _init_online_object_dino_teacher(self) -> None:
        if not self.object_dino_online:
            return
        if not self.object_dino_model_path:
            raise ValueError("`object_dino_model_path` is required when `object_dino_online=true`.")
        if len(self.object_dino_teacher_layers) != 4:
            raise ValueError(
                "`object_dino_teacher_layers` must contain 4 layers for V2 DINO supervision, "
                f"got {self.object_dino_teacher_layers}."
            )
        if self.object_dino_crop_size <= 0:
            raise ValueError(f"`object_dino_crop_size` must be positive, got {self.object_dino_crop_size}.")
        if self.object_dino_bbox_expand < 1.0:
            raise ValueError(f"`object_dino_bbox_expand` must be >= 1.0, got {self.object_dino_bbox_expand}.")
        from transformers import AutoModel

        try:
            teacher = AutoModel.from_pretrained(self.object_dino_model_path, trust_remote_code=True)
        except ValueError as exc:
            if "dinov3_vit" in str(exc):
                raise RuntimeError(
                    "Online DINOv3 supervision requires a transformers build that supports "
                    "model_type=dinov3_vit. The current environment cannot load "
                    f"{self.object_dino_model_path}. Use the Turbo environment or upgrade "
                    "the DIDO environment transformers before enabling object_dino_online."
                ) from exc
            raise
        teacher.eval()
        teacher.requires_grad_(False)
        self.object_dino_teacher = teacher
        self.object_dino_num_register_tokens = int(getattr(teacher.config, "num_register_tokens", 4))

    @staticmethod
    def _expand_xyxy(box: torch.Tensor, scale: float) -> torch.Tensor:
        if scale == 1.0:
            return box
        x1, y1, x2, y2 = box.unbind(dim=-1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        width = (x2 - x1) * scale
        height = (y2 - y1) * scale
        expanded = torch.stack(
            (
                cx - 0.5 * width,
                cy - 0.5 * height,
                cx + 0.5 * width,
                cy + 0.5 * height,
            ),
            dim=-1,
        )
        return expanded.clamp(0.0, 1.0)

    def _crop_object_dino_inputs(
        self,
        video_tensor: torch.Tensor,
        object_bbox_xyxy_final: torch.Tensor,
    ) -> torch.Tensor:
        if video_tensor.ndim != 5:
            raise ValueError(f"`video_tensor` must be [B,3,T,H,W], got {tuple(video_tensor.shape)}.")
        if object_bbox_xyxy_final.ndim != 3 or object_bbox_xyxy_final.shape[-1] != 4:
            raise ValueError(
                "`object_bbox_xyxy_final` must be [B,33,4] or [B,T,4], "
                f"got {tuple(object_bbox_xyxy_final.shape)}."
            )
        batch_size, _, _, height, width = video_tensor.shape
        if object_bbox_xyxy_final.shape[0] != batch_size:
            raise ValueError(
                "`object_bbox_xyxy_final` batch mismatch: "
                f"got {object_bbox_xyxy_final.shape[0]} vs {batch_size}."
            )

        frames = ((video_tensor[:, :, 0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        boxes = object_bbox_xyxy_final[:, 0].to(device=frames.device, dtype=torch.float32).clamp(0.0, 1.0)
        boxes = self._expand_xyxy(boxes, self.object_dino_bbox_expand)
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
            crop = F.interpolate(
                crop,
                size=(self.object_dino_crop_size, self.object_dino_crop_size),
                mode="bilinear",
                align_corners=False,
            )
            crops.append(crop.squeeze(0))
        crops = torch.stack(crops, dim=0)
        mean = crops.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = crops.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (crops - mean) / std

    @torch.no_grad()
    def _compute_online_object_dino_tokens(
        self,
        video_tensor: torch.Tensor,
        object_bbox_xyxy_final: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.object_dino_teacher is None:
            return None
        if object_bbox_xyxy_final is None:
            raise ValueError("Online V2 DINO supervision requires `object_bbox_xyxy_final` in the training sample.")
        crops = self._crop_object_dino_inputs(
            video_tensor=video_tensor,
            object_bbox_xyxy_final=object_bbox_xyxy_final,
        )
        teacher_device = next(self.object_dino_teacher.parameters()).device
        crops = crops.to(device=teacher_device, dtype=torch.float32)
        outputs = self.object_dino_teacher(pixel_values=crops, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        selected = []
        for layer in self.object_dino_teacher_layers:
            index = layer if layer >= 0 else len(hidden_states) + layer
            if index < 0 or index >= len(hidden_states):
                raise ValueError(f"DINOv3 teacher layer {layer} outside hidden_states length {len(hidden_states)}")
            hidden = hidden_states[index]
            cls = hidden[:, 0:1]
            patch = hidden[:, 1 + self.object_dino_num_register_tokens:]
            if patch.shape[1] != 16:
                raise ValueError(f"Expected 16 DINOv3 patch tokens at layer {layer}, got {patch.shape[1]}.")
            tokens = torch.cat([cls, patch], dim=1)
            if tokens.shape[-1] != int(getattr(self.video_expert, "object_dino_dim", tokens.shape[-1])):
                raise ValueError(
                    "DINOv3 hidden dim does not match video expert object_dino_dim: "
                    f"{tokens.shape[-1]} vs {getattr(self.video_expert, 'object_dino_dim', None)}."
                )
            if self.object_dino_token_layernorm:
                if hasattr(self.object_dino_teacher, "norm"):
                    norm_param = next(self.object_dino_teacher.norm.parameters(), None)
                    norm_dtype = tokens.dtype if norm_param is None else norm_param.dtype
                    tokens = self.object_dino_teacher.norm(tokens.to(dtype=norm_dtype)).to(dtype=tokens.dtype)
                else:
                    tokens = F.layer_norm(tokens.float(), (tokens.shape[-1],)).to(dtype=tokens.dtype)
            selected.append(tokens.detach())
        return torch.stack(selected, dim=1).to(device=self.device, dtype=torch.float32)

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    @torch.no_grad()
    def _encode_first_frame_latents_from_video(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if video_tensor.ndim != 5:
            raise ValueError(f"`video_tensor` must be 5D [B,3,T,H,W], got shape {tuple(video_tensor.shape)}")
        if video_tensor.shape[1] != 3:
            raise ValueError(f"`video_tensor` channel dimension must be 3, got shape {tuple(video_tensor.shape)}")
        first_frames = [frame.unsqueeze(1) for frame in video_tensor[:, :, 0]]
        z = self.vae.encode(
            first_frames,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    def _make_video_latent_noise(
        self,
        first_frame_latents: torch.Tensor,
        num_video_frames: int,
        generator: Optional[torch.Generator] = None,
        rand_device: str | torch.device | None = None,
    ) -> torch.Tensor:
        if first_frame_latents.ndim != 5:
            raise ValueError(
                "`first_frame_latents` must be [B,C,1,H,W], "
                f"got shape {tuple(first_frame_latents.shape)}."
            )
        if first_frame_latents.shape[2] != 1:
            raise ValueError(
                "`first_frame_latents` temporal dim must be 1, "
                f"got shape {tuple(first_frame_latents.shape)}."
            )
        if num_video_frames % 4 != 1:
            raise ValueError(f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}.")
        latent_t = (int(num_video_frames) - 1) // int(self.vae.temporal_downsample_factor) + 1
        if latent_t < 1:
            raise ValueError(f"`num_video_frames` produced invalid latent_t={latent_t}.")
        noise_device = first_frame_latents.device if rand_device is None else torch.device(rand_device)
        latents = torch.randn(
            (
                first_frame_latents.shape[0],
                first_frame_latents.shape[1],
                latent_t,
                first_frame_latents.shape[3],
                first_frame_latents.shape[4],
            ),
            generator=generator,
            device=noise_device,
            dtype=torch.float32,
        ).to(device=first_frame_latents.device, dtype=first_frame_latents.dtype)
        latents[:, :, 0:1] = first_frame_latents
        return latents

    @staticmethod
    def _replace_first_video_latent(
        latents_video: torch.Tensor,
        first_frame_latents: torch.Tensor,
    ) -> torch.Tensor:
        if latents_video.shape[:2] != first_frame_latents.shape[:2] or latents_video.shape[3:] != first_frame_latents.shape[3:]:
            raise ValueError(
                "Cannot replace first video latent with mismatched shape: "
                f"latents={tuple(latents_video.shape)} first={tuple(first_frame_latents.shape)}."
            )
        return torch.cat([first_frame_latents, latents_video[:, :, 1:]], dim=2)

    def _convert_video_flow_to_x0(
        self,
        flow_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        if flow_pred.shape != noisy_latents.shape:
            raise ValueError(
                "Video flow/x_t shape mismatch: "
                f"flow={tuple(flow_pred.shape)} x_t={tuple(noisy_latents.shape)}."
            )
        sigma = (timestep.to(device=noisy_latents.device, dtype=torch.float64) / float(self.infer_video_scheduler.num_train_timesteps))
        if sigma.ndim == 0:
            sigma = sigma.reshape(1)
        if sigma.ndim != 1 or sigma.shape[0] != noisy_latents.shape[0]:
            raise ValueError(
                "`timestep` must be scalar or [B] for video flow-to-x0 conversion, "
                f"got shape {tuple(timestep.shape)} for batch {noisy_latents.shape[0]}."
            )
        sigma = sigma.view(-1, *([1] * (noisy_latents.ndim - 1)))
        x0 = noisy_latents.to(dtype=torch.float64) - sigma * flow_pred.to(dtype=torch.float64)
        return x0.to(dtype=flow_pred.dtype)

    def _predict_future_video_latents(
        self,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_video_frames: int,
        fuse_vae_embedding_in_latents: bool,
        num_inference_steps: int,
        *,
        detach: bool = False,
        sigma_shift: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
        rand_device: str | torch.device | None = None,
    ) -> torch.Tensor:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}.")
        latents_video = self._make_video_latent_noise(
            first_frame_latents=first_frame_latents,
            num_video_frames=num_video_frames,
            generator=generator,
            rand_device=rand_device,
        )
        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=int(num_inference_steps),
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )

        grad_context = torch.no_grad() if detach else torch.enable_grad()
        with grad_context:
            for step_t_video, _step_delta_video in zip(infer_timesteps_video, infer_deltas_video):
                timestep_video = step_t_video.expand(latents_video.shape[0]).to(
                    dtype=latents_video.dtype,
                    device=self.device,
                )
                pred_video = self.video_expert(
                    x=latents_video,
                    timestep=timestep_video,
                    context=context,
                    context_mask=context_mask,
                    action=None,
                    fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                )
                latents_video = self._convert_video_flow_to_x0(
                    flow_pred=pred_video,
                    noisy_latents=latents_video,
                    timestep=timestep_video,
                )
                latents_video = self._replace_first_video_latent(latents_video, first_frame_latents)
        if detach:
            latents_video = latents_video.detach()
        return self._replace_first_video_latent(latents_video, first_frame_latents)

    def _build_action_video_condition_latents(
        self,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_video_frames: int,
        fuse_vae_embedding_in_latents: bool,
        generator: Optional[torch.Generator] = None,
        rand_device: str | torch.device | None = None,
    ) -> torch.Tensor:
        if self.video_condition_mode == "current_frame":
            return first_frame_latents
        cache_modes = {"predicted_latent_cache", "predicted_ft_trajectory_cache"}
        if self.video_condition_mode in cache_modes:
            raise NotImplementedError(
                f"`video_condition_mode={self.video_condition_mode}` does not build standalone "
                "condition latents; use its video-cache preparation helper instead."
            )
        if self.video_condition_num_inference_steps is None:
            raise ValueError(
                "`video_condition_num_inference_steps` is required when "
                f"`video_condition_mode={self.video_condition_mode}`."
            )
        return self._predict_future_video_latents(
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            num_video_frames=num_video_frames,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            num_inference_steps=self.video_condition_num_inference_steps,
            detach=self.video_condition_detach,
            sigma_shift=self.video_condition_sigma_shift,
            generator=generator,
            rand_device=rand_device,
        )

    def _prepare_predicted_latent_cache_video_condition(
        self,
        *,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_video_frames: int,
        fuse_vae_embedding_in_latents: bool,
        action_seq_len: int,
        collect_object_readouts: bool,
        generator: Optional[torch.Generator] = None,
        rand_device: str | torch.device | None = None,
    ) -> dict[str, Any]:
        if self.video_condition_mode != "predicted_latent_cache":
            raise ValueError(
                "`_prepare_predicted_latent_cache_video_condition` requires "
                f"`video_condition_mode=predicted_latent_cache`, got {self.video_condition_mode!r}."
            )
        if self.video_condition_num_inference_steps != 1:
            raise ValueError(
                "`video_condition_mode=predicted_latent_cache` requires "
                f"`video_condition_num_inference_steps=1`, got {self.video_condition_num_inference_steps}."
            )
        latents_video = self._make_video_latent_noise(
            first_frame_latents=first_frame_latents,
            num_video_frames=num_video_frames,
            generator=generator,
            rand_device=rand_device,
        )
        infer_timesteps_video, _infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=1,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=self.video_condition_sigma_shift,
        )
        timestep_video = infer_timesteps_video[0].expand(latents_video.shape[0]).to(
            dtype=latents_video.dtype,
            device=self.device,
        )
        return self._prepare_video_cache_stage(
            latents_video=latents_video,
            timestep_video=timestep_video,
            video_target_noise=latents_video,
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            action_seq_len=action_seq_len,
            collect_object_readouts=collect_object_readouts,
            trajectory_num_steps=1,
        )

    def _prepare_video_cache_stage(
        self,
        *,
        latents_video: torch.Tensor,
        timestep_video: torch.Tensor,
        video_target_noise: torch.Tensor,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        action_seq_len: int,
        collect_object_readouts: bool,
        trajectory_num_steps: float,
    ) -> dict[str, Any]:

        grad_context = torch.no_grad() if self.video_condition_detach or not torch.is_grad_enabled() else torch.enable_grad()
        with grad_context:
            video_pre = self.video_expert.pre_dit(
                x=latents_video,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=int(action_seq_len),
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
                video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
            )
            expected_total = video_seq_len + int(action_seq_len)
            if attention_mask.shape != (expected_total, expected_total):
                raise ValueError(
                    "Predicted-latent-cache MoT mask shape mismatch: "
                    f"mask={tuple(attention_mask.shape)} expected=({expected_total}, {expected_total})."
                )
            prefill = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                kv_merge_config=self._video_kv_merge_config_for_prefill(video_pre),
                collect_object_readouts=collect_object_readouts,
                return_video_tokens=True,
            )
            video_tokens = prefill["video_tokens"]
            pred_video_flow = self.video_expert.post_dit(video_tokens, video_pre)
            pred_video_x0 = self._convert_video_flow_to_x0(
                flow_pred=pred_video_flow,
                noisy_latents=latents_video,
                timestep=timestep_video,
            )
            pred_video_x0 = self._replace_first_video_latent(pred_video_x0, first_frame_latents)

        video_kv_cache = prefill["kv_cache"]
        if self.video_condition_detach:
            pred_video_flow = pred_video_flow.detach()
            pred_video_x0 = pred_video_x0.detach()
        action_video_seq_len = video_seq_len
        action_attention_mask = attention_mask
        if self.mot_video_kv_merge_enabled:
            if not video_kv_cache:
                raise ValueError("Video K/V cache is empty after predicted-latent-cache prefill.")
            action_video_seq_len = int(video_kv_cache[0]["k"].shape[1])
            action_attention_mask = self._action_cache_attention_mask(
                video_seq_len=action_video_seq_len,
                action_seq_len=int(action_seq_len),
                device=video_pre["tokens"].device,
            )
        return {
            "video_pre": video_pre,
            "video_tokens": video_tokens,
            "video_kv_cache": video_kv_cache,
            "action_video_seq_len": action_video_seq_len,
            "action_attention_mask": action_attention_mask,
            "object_readouts": prefill.get("object_readouts"),
            "pred_video_flow": pred_video_flow,
            "pred_video_x0": pred_video_x0,
            "noisy_video_latents": latents_video,
            "video_target_noise": video_target_noise,
            "timestep_video": timestep_video,
            "trajectory_num_steps": float(trajectory_num_steps),
        }

    def _prepare_ft_trajectory_cache_video_condition(
        self,
        *,
        first_frame_latents: torch.Tensor,
        clean_video_latents: torch.Tensor | None = None,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_video_frames: int,
        fuse_vae_embedding_in_latents: bool,
        action_seq_len: int,
        collect_object_readouts: bool,
        sample_training_depth: bool,
        generator: Optional[torch.Generator] = None,
        rand_device: str | torch.device | None = None,
    ) -> dict[str, Any]:
        if self.video_condition_mode != "predicted_ft_trajectory_cache":
            raise ValueError(
                "`_prepare_ft_trajectory_cache_video_condition` requires "
                f"`video_condition_mode=predicted_ft_trajectory_cache`, got {self.video_condition_mode!r}."
            )
        timesteps = self._ft_trajectory_timesteps(
            device=first_frame_latents.device,
            dtype=first_frame_latents.dtype,
        )
        if sample_training_depth:
            if clean_video_latents is None:
                raise ValueError("FT trajectory training requires `clean_video_latents`.")
            if clean_video_latents.shape[0] != first_frame_latents.shape[0]:
                raise ValueError(
                    "FT trajectory clean/first-frame batch mismatch: "
                    f"clean={clean_video_latents.shape[0]} first={first_frame_latents.shape[0]}."
                )
            depths = self._sample_ft_training_depths(
                batch_size=clean_video_latents.shape[0],
                device=clean_video_latents.device,
            )
            timestep_video = timesteps.index_select(0, depths - 1)
            noise_device = first_frame_latents.device if rand_device is None else torch.device(rand_device)
            video_target_noise = torch.randn(
                clean_video_latents.shape,
                generator=generator,
                device=noise_device,
                dtype=torch.float32,
            ).to(device=clean_video_latents.device, dtype=clean_video_latents.dtype)
            latents_video = self.infer_video_scheduler.add_noise(
                clean_video_latents,
                video_target_noise,
                timestep_video,
            )
            latents_video = self._replace_first_video_latent(latents_video, first_frame_latents)
            return self._prepare_video_cache_stage(
                latents_video=latents_video,
                timestep_video=timestep_video,
                video_target_noise=video_target_noise,
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                action_seq_len=action_seq_len,
                collect_object_readouts=collect_object_readouts,
                trajectory_num_steps=float(depths.float().mean().item()),
            )

        depth = int(self.video_condition_num_inference_steps)
        latents_video = self._make_video_latent_noise(
            first_frame_latents=first_frame_latents,
            num_video_frames=num_video_frames,
            generator=generator,
            rand_device=rand_device,
        )
        video_target_noise = latents_video

        for stage_index in range(depth - 1):
            timestep_video = timesteps[stage_index].expand(latents_video.shape[0])
            with torch.no_grad():
                pred_video_flow = self.video_expert(
                    x=latents_video,
                    timestep=timestep_video,
                    context=context,
                    context_mask=context_mask,
                    action=None,
                    fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                )
                pred_video_x0 = self._convert_video_flow_to_x0(
                    flow_pred=pred_video_flow,
                    noisy_latents=latents_video,
                    timestep=timestep_video,
                )
                pred_video_x0 = self._replace_first_video_latent(pred_video_x0, first_frame_latents)

                noise_device = first_frame_latents.device if rand_device is None else torch.device(rand_device)
                video_target_noise = torch.randn(
                    pred_video_x0.shape,
                    generator=generator,
                    device=noise_device,
                    dtype=torch.float32,
                ).to(device=pred_video_x0.device, dtype=pred_video_x0.dtype)
                next_timestep = timesteps[stage_index + 1].expand(latents_video.shape[0])
                latents_video = self.infer_video_scheduler.add_noise(
                    pred_video_x0,
                    video_target_noise,
                    next_timestep,
                )
                latents_video = self._replace_first_video_latent(latents_video, first_frame_latents)

        timestep_video = timesteps[depth - 1].expand(latents_video.shape[0])
        return self._prepare_video_cache_stage(
            latents_video=latents_video,
            timestep_video=timestep_video,
            video_target_noise=video_target_noise,
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            action_seq_len=action_seq_len,
            collect_object_readouts=collect_object_readouts,
            trajectory_num_steps=depth,
        )

    def _prepare_action_video_cache(self, *, training: bool, **kwargs) -> dict[str, Any]:
        if self.video_condition_mode == "predicted_latent_cache":
            return self._prepare_predicted_latent_cache_video_condition(**kwargs)
        if self.video_condition_mode == "predicted_ft_trajectory_cache":
            return self._prepare_ft_trajectory_cache_video_condition(
                sample_training_depth=training,
                **kwargs,
            )
        raise ValueError(f"`video_condition_mode={self.video_condition_mode}` is not a video-cache mode.")

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def _prepare_object_targets(self, sample, batch_size: int) -> dict[str, torch.Tensor | None]:
        bbox = sample.get("object_bbox_cxcywh_norm", None)
        dino = sample.get("object_dino_tokens", None)
        object_bbox_traj = sample.get("object_bbox_traj", None)
        gripper_bbox_traj = sample.get("gripper_bbox_traj", None)
        object_bbox_xyxy_final = sample.get("object_bbox_xyxy_final", None)
        if bbox is None and "frame0_bbox_cxcywh_norm" in sample:
            bbox = sample["frame0_bbox_cxcywh_norm"]
        if dino is None and "frame0_dino_tokens" in sample:
            dino = sample["frame0_dino_tokens"]

        if bbox is not None:
            if bbox.ndim != 2 or bbox.shape[0] != batch_size or bbox.shape[1] != 4:
                raise ValueError(
                    "`object_bbox_cxcywh_norm` must be [B,4], "
                    f"got shape {tuple(bbox.shape)} for batch_size={batch_size}."
                )
            bbox = bbox.to(device=self.device, dtype=torch.float32, non_blocking=True)

        if dino is not None:
            if dino.ndim not in (3, 4):
                raise ValueError(
                    "`object_dino_tokens` must be [B,N,D] or [B,L,N,D], "
                    f"got shape {tuple(dino.shape)}."
                )
            if dino.shape[0] != batch_size:
                raise ValueError(
                    "`object_dino_tokens` batch mismatch: "
                    f"got {dino.shape[0]} vs {batch_size}."
                )
            dino = dino.to(device=self.device, dtype=torch.float32, non_blocking=True)

        for name, traj in (
            ("object_bbox_traj", object_bbox_traj),
            ("gripper_bbox_traj", gripper_bbox_traj),
        ):
            if traj is None:
                continue
            if traj.ndim != 3 or traj.shape[0] != batch_size or traj.shape[1:] != (33, 4):
                raise ValueError(
                    f"`{name}` must be [B,33,4], "
                    f"got shape {tuple(traj.shape)} for batch_size={batch_size}."
                )
        if object_bbox_traj is not None:
            object_bbox_traj = object_bbox_traj.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if gripper_bbox_traj is not None:
            gripper_bbox_traj = gripper_bbox_traj.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if object_bbox_xyxy_final is not None:
            if (
                object_bbox_xyxy_final.ndim != 3
                or object_bbox_xyxy_final.shape[0] != batch_size
                or object_bbox_xyxy_final.shape[-1] != 4
            ):
                raise ValueError(
                    "`object_bbox_xyxy_final` must be [B,T,4], "
                    f"got shape {tuple(object_bbox_xyxy_final.shape)} for batch_size={batch_size}."
                )
            object_bbox_xyxy_final = object_bbox_xyxy_final.to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )

        return {
            "bbox": bbox,
            "dino": dino,
            "object_bbox_traj": object_bbox_traj,
            "gripper_bbox_traj": gripper_bbox_traj,
            "object_bbox_xyxy_final": object_bbox_xyxy_final,
        }

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "DIDO training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for DIDO training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        input_latents = None
        first_frame_latents = None
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        if self.action_only_video_context:
            if not fuse_flag:
                raise ValueError(
                    "`loss.action_only_video_context=true` requires `fuse_vae_embedding_in_latents=true`."
                )
            if self.action_only_video_loss and self.video_condition_mode not in {
                "predicted_latent_cache",
                "predicted_ft_trajectory_cache",
            }:
                raise ValueError(
                    "`loss.action_only_video_loss=true` currently requires "
                    "a predicted video-cache condition mode."
                )
            if self.loss_lambda_video != 0.0 and not self.action_only_video_loss:
                raise ValueError(
                    "`loss.action_only_video_context=true` requires `loss.lambda_video=0.0` "
                    "unless `loss.action_only_video_loss=true` is enabled."
                )
            first_frame_latents = self._encode_first_frame_latents_from_video(input_video, tiled=tiled)
            if self.action_only_video_loss or self.video_condition_mode == "predicted_ft_trajectory_cache":
                input_latents = self._encode_video_latents(input_video, tiled=tiled)
        else:
            input_latents = self._encode_video_latents(input_video, tiled=tiled)
            if fuse_flag:
                first_frame_latents = input_latents[:, :, 0:1]

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        object_targets = self._prepare_object_targets(sample, batch_size=batch_size)
        if (
            self._object_aware_version() == "v2_densebbox"
            and object_targets.get("dino") is None
            and self.loss_lambda_dino_v2 != 0.0
            and self.object_dino_online
        ):
            object_targets["dino"] = self._compute_online_object_dino_tokens(
                video_tensor=input_video,
                object_bbox_xyxy_final=object_targets.get("object_bbox_xyxy_final"),
            )

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "num_video_frames": num_frames,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "object_targets": object_targets,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        video_object_token_count: int = 0,
    ) -> torch.Tensor:
        if video_object_token_count < 0:
            raise ValueError(
                f"`video_object_token_count` must be non-negative, got {video_object_token_count}"
            )
        if video_object_token_count > video_seq_len:
            raise ValueError(
                "`video_object_token_count` cannot exceed `video_seq_len`, "
                f"got {video_object_token_count} and {video_seq_len}."
            )
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
            object_token_count=video_object_token_count,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> video condition
        if bool(getattr(self, "use_predicted_future_latent_condition", False)):
            visible_video_tokens = video_seq_len
        else:
            real_video_seq_len = video_seq_len - video_object_token_count
            first_frame_tokens = min(video_tokens_per_frame, real_video_seq_len)
            visible_video_tokens = video_object_token_count + first_frame_tokens
        mask[video_seq_len:, :visible_video_tokens] = True
        return mask

    def _video_kv_merge_config_for_prefill(self, video_pre: dict) -> dict | None:
        if not self.mot_video_kv_merge_enabled:
            return None
        meta = video_pre["meta"]
        f, h, w = (int(x) for x in meta["grid_size"])
        config = dict(self.mot_video_kv_merge)
        config["enabled"] = True
        config["num_frames"] = f
        config["grid_hw"] = (h, w)
        config["object_token_count"] = int(meta.get("object_token_count", 0))
        return config

    @staticmethod
    def _action_cache_attention_mask(
        *,
        video_seq_len: int,
        action_seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = int(video_seq_len) + int(action_seq_len)
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)
        mask[video_seq_len:, :total_seq_len] = True
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    @staticmethod
    def _cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
        cx, cy, w, h = box.unbind(dim=-1)
        half_w = w.clamp(min=0.0) * 0.5
        half_h = h.clamp(min=0.0) * 0.5
        return torch.stack(
            [
                cx - half_w,
                cy - half_h,
                cx + half_w,
                cy + half_h,
            ],
            dim=-1,
        )

    @classmethod
    def _giou_loss_cxcywh(cls, pred_box: torch.Tensor, target_box: torch.Tensor) -> torch.Tensor:
        pred_xyxy = cls._cxcywh_to_xyxy(pred_box.float())
        target_xyxy = cls._cxcywh_to_xyxy(target_box.float())

        inter_lt = torch.maximum(pred_xyxy[..., :2], target_xyxy[..., :2])
        inter_rb = torch.minimum(pred_xyxy[..., 2:], target_xyxy[..., 2:])
        inter_wh = (inter_rb - inter_lt).clamp(min=0.0)
        inter = inter_wh[..., 0] * inter_wh[..., 1]

        pred_wh = (pred_xyxy[..., 2:] - pred_xyxy[..., :2]).clamp(min=0.0)
        target_wh = (target_xyxy[..., 2:] - target_xyxy[..., :2]).clamp(min=0.0)
        pred_area = pred_wh[..., 0] * pred_wh[..., 1]
        target_area = target_wh[..., 0] * target_wh[..., 1]
        union = pred_area + target_area - inter
        iou = inter / union.clamp(min=1e-6)

        enc_lt = torch.minimum(pred_xyxy[..., :2], target_xyxy[..., :2])
        enc_rb = torch.maximum(pred_xyxy[..., 2:], target_xyxy[..., 2:])
        enc_wh = (enc_rb - enc_lt).clamp(min=0.0)
        enc_area = enc_wh[..., 0] * enc_wh[..., 1]
        giou = iou - (enc_area - union) / enc_area.clamp(min=1e-6)
        return (1.0 - giou).mean()

    def _object_loss_warmup(self) -> float:
        if self.object_loss_warmup_steps <= 0:
            return 1.0
        return min(float(getattr(self, "current_train_step", 0)) / float(self.object_loss_warmup_steps), 1.0)

    def _object_aware_version(self) -> str:
        return str(getattr(self.video_expert, "object_aware_version", "v1_frame0_cache"))

    def _zero_object_metrics(self, *, warmup: float = 0.0) -> dict[str, float]:
        return {
            "loss_object_bbox": 0.0,
            "loss_object_bbox_giou": 0.0,
            "loss_object_dino": 0.0,
            "loss_object_total": 0.0,
            "loss_object_v2": 0.0,
            "loss_object_v2_object_bbox": 0.0,
            "loss_object_v2_object_bbox_smooth_l1": 0.0,
            "loss_object_v2_object_bbox_giou": 0.0,
            "loss_object_v2_gripper_bbox": 0.0,
            "loss_object_v2_gripper_bbox_smooth_l1": 0.0,
            "loss_object_v2_gripper_bbox_giou": 0.0,
            "loss_object_v2_dino": 0.0,
            "loss_object_v2_dino_weighted": 0.0,
            "lambda_object_bbox_ft_effective": 0.0,
            "lambda_gripper_bbox_ft_effective": 0.0,
            "lambda_dino_v2_ft_effective": 0.0,
            "object_loss_warmup": float(warmup),
        }

    def _should_collect_object_readouts(self, object_targets: dict[str, torch.Tensor | None]) -> bool:
        if self._object_aware_version() == "v2_densebbox":
            has_v2_target = (
                object_targets.get("object_bbox_traj") is not None
                or object_targets.get("gripper_bbox_traj") is not None
            )
            return bool(
                self.require_object_targets
                or self.loss_lambda_object_bbox_v2 != 0.0
                or self.loss_lambda_gripper_bbox_v2 != 0.0
                or self.loss_lambda_dino_v2 != 0.0
                or has_v2_target
            )

        has_target = (
            object_targets.get("bbox") is not None
            or object_targets.get("dino") is not None
        )
        wants_loss = (
            self.require_object_targets
            or self.loss_lambda_bbox != 0.0
            or self.loss_lambda_bbox_giou != 0.0
            or self.loss_lambda_dino != 0.0
            or has_target
        )
        return bool(wants_loss)

    def _compute_object_v2_losses(
        self,
        object_readouts: dict,
        object_targets: dict[str, torch.Tensor | None],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        object_target = object_targets.get("object_bbox_traj")
        gripper_target = object_targets.get("gripper_bbox_traj")
        dino_target = object_targets.get("dino")
        if object_target is None or gripper_target is None:
            raise ValueError("V2 object-aware training requires `object_bbox_traj` and `gripper_bbox_traj` in the training sample.")

        pred_object = object_readouts["object_bbox_traj"].float()
        pred_gripper = object_readouts["gripper_bbox_traj"].float()
        if pred_object.shape != object_target.shape:
            raise ValueError(
                "V2 object bbox trajectory shape mismatch: "
                f"pred={tuple(pred_object.shape)} target={tuple(object_target.shape)}"
            )
        if pred_gripper.shape != gripper_target.shape:
            raise ValueError(
                "V2 gripper bbox trajectory shape mismatch: "
                f"pred={tuple(pred_gripper.shape)} target={tuple(gripper_target.shape)}"
            )

        object_target = object_target.to(device=pred_object.device, dtype=pred_object.dtype)
        gripper_target = gripper_target.to(device=pred_gripper.device, dtype=pred_gripper.dtype)
        object_smooth_l1 = F.smooth_l1_loss(pred_object, object_target)
        object_giou = self._giou_loss_cxcywh(pred_object, object_target)
        object_bbox_loss = object_smooth_l1 + self.loss_lambda_bbox_giou * object_giou
        gripper_smooth_l1 = F.smooth_l1_loss(pred_gripper, gripper_target)
        gripper_giou = self._giou_loss_cxcywh(pred_gripper, gripper_target)
        gripper_bbox_loss = gripper_smooth_l1 + self.loss_lambda_bbox_giou * gripper_giou

        warmup = self._object_loss_warmup()
        lambda_object_bbox = self.loss_lambda_object_bbox_v2 * warmup
        lambda_gripper_bbox = self.loss_lambda_gripper_bbox_v2 * warmup
        lambda_dino = self.loss_lambda_dino_v2 * warmup
        if dino_target is None:
            lambda_dino = 0.0

        weighted_object = lambda_object_bbox * object_bbox_loss
        weighted_gripper = lambda_gripper_bbox * gripper_bbox_loss
        weighted = weighted_object + weighted_gripper

        dino_l1 = pred_object.sum() * 0.0
        weighted_dino = dino_l1
        if dino_target is not None and lambda_dino != 0.0:
            dino_pred = object_readouts["dino_tokens"].float()
            if dino_pred.ndim != 4 or dino_pred.shape[1] != 4:
                raise ValueError(f"V2 DINO readout must be [B,4,N,D], got {tuple(dino_pred.shape)}")
            dino_target = dino_target.to(device=dino_pred.device, dtype=dino_pred.dtype)
            if dino_target.shape != dino_pred.shape:
                raise ValueError(
                    "V2 DINO token shape mismatch: "
                    f"pred={tuple(dino_pred.shape)} target={tuple(dino_target.shape)}"
                )
            dino_l1 = F.l1_loss(dino_pred, dino_target)
            weighted_dino = lambda_dino * dino_l1
            weighted = weighted + weighted_dino

        metrics = self._zero_object_metrics(warmup=warmup)
        metrics.update({
            "loss_object_v2": float(weighted.detach().item()),
            "loss_object_v2_object_bbox": float(object_bbox_loss.detach().item()),
            "loss_object_v2_object_bbox_smooth_l1": float(object_smooth_l1.detach().item()),
            "loss_object_v2_object_bbox_giou": float(object_giou.detach().item()),
            "loss_object_v2_gripper_bbox": float(gripper_bbox_loss.detach().item()),
            "loss_object_v2_gripper_bbox_smooth_l1": float(gripper_smooth_l1.detach().item()),
            "loss_object_v2_gripper_bbox_giou": float(gripper_giou.detach().item()),
            "loss_object_v2_dino": float(dino_l1.detach().item()),
            "loss_object_v2_dino_weighted": float(weighted_dino.detach().item()),
            "loss_object_total": float(weighted.detach().item()),
            "lambda_object_bbox_ft_effective": float(lambda_object_bbox),
            "lambda_gripper_bbox_ft_effective": float(lambda_gripper_bbox),
            "lambda_dino_v2_ft_effective": float(lambda_dino),
        })
        return weighted, metrics

    def _compute_object_losses(
        self,
        object_readouts: Optional[dict],
        object_targets: dict[str, torch.Tensor | None],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self._object_aware_version() == "v2_densebbox":
            has_v2_target = (
                object_targets.get("object_bbox_traj") is not None
                or object_targets.get("gripper_bbox_traj") is not None
            )
            wants_v2_loss = (
                self.require_object_targets
                or self.loss_lambda_object_bbox_v2 != 0.0
                or self.loss_lambda_gripper_bbox_v2 != 0.0
                or self.loss_lambda_dino_v2 != 0.0
                or has_v2_target
            )
            if not wants_v2_loss:
                return torch.zeros((), device=self.device, dtype=torch.float32), self._zero_object_metrics()
            if object_readouts is None:
                raise ValueError("V2 object targets/losses require MoT object readouts, but none were collected.")
            return self._compute_object_v2_losses(
                object_readouts=object_readouts,
                object_targets=object_targets,
            )

        bbox_target = object_targets.get("bbox")
        dino_target = object_targets.get("dino")
        has_target = bbox_target is not None or dino_target is not None
        wants_loss = (
            self.require_object_targets
            or self.loss_lambda_bbox != 0.0
            or self.loss_lambda_bbox_giou != 0.0
            or self.loss_lambda_dino != 0.0
            or has_target
        )
        if not wants_loss:
            return torch.zeros((), device=self.device, dtype=torch.float32), {
                "loss_object_bbox": 0.0,
                "loss_object_bbox_giou": 0.0,
                "loss_object_dino": 0.0,
                "loss_object_total": 0.0,
                "object_loss_warmup": 0.0,
            }
        if self.require_object_targets and (bbox_target is None or dino_target is None):
            raise ValueError(
                "`require_object_targets=true` requires both `object_bbox_cxcywh_norm` "
                "and `object_dino_tokens` in the training sample."
            )
        if object_readouts is None:
            raise ValueError("Object targets/losses require MoT object readouts, but none were collected.")

        bbox_pred = object_readouts["bbox_cxcywh_norm"].float()
        dino_pred = object_readouts["dino_tokens"].float()
        if bbox_pred.ndim != 3 or bbox_pred.shape[-1] != 4:
            raise ValueError(f"Object bbox readout must be [B,L,4], got {tuple(bbox_pred.shape)}")
        if dino_pred.ndim != 4:
            raise ValueError(f"Object DINO readout must be [B,L,N,D], got {tuple(dino_pred.shape)}")

        base_zero = bbox_pred.sum() * 0.0 + dino_pred.sum() * 0.0
        loss_bbox = base_zero
        loss_bbox_giou = base_zero
        loss_dino = base_zero

        if bbox_target is not None:
            bbox_target = bbox_target.to(device=bbox_pred.device, dtype=bbox_pred.dtype)
            bbox_target_expanded = bbox_target.unsqueeze(1).expand_as(bbox_pred)
            loss_bbox = F.l1_loss(bbox_pred, bbox_target_expanded)
            loss_bbox_giou = self._giou_loss_cxcywh(bbox_pred, bbox_target_expanded)

        if dino_target is not None:
            dino_target = dino_target.to(device=dino_pred.device, dtype=dino_pred.dtype)
            if dino_target.ndim == 3:
                if dino_target.shape[1:] != dino_pred.shape[2:]:
                    raise ValueError(
                        "Object DINO target shape mismatch: "
                        f"target={tuple(dino_target.shape)} pred={tuple(dino_pred.shape)}"
                    )
                dino_target = dino_target.unsqueeze(1).expand_as(dino_pred)
            elif dino_target.ndim == 4:
                if dino_target.shape[1] == 1:
                    dino_target = dino_target.expand_as(dino_pred)
                elif dino_target.shape[1] != dino_pred.shape[1]:
                    raise ValueError(
                        "Object DINO target layer count mismatch: "
                        f"target={tuple(dino_target.shape)} pred={tuple(dino_pred.shape)}"
                    )
                if dino_target.shape[2:] != dino_pred.shape[2:]:
                    raise ValueError(
                        "Object DINO target token/dim mismatch: "
                        f"target={tuple(dino_target.shape)} pred={tuple(dino_pred.shape)}"
                    )
            else:
                raise ValueError(f"Object DINO target must be [B,N,D] or [B,L,N,D], got {tuple(dino_target.shape)}")
            loss_dino = F.l1_loss(dino_pred, dino_target)

        warmup = self._object_loss_warmup()
        weighted = warmup * (
            self.loss_lambda_bbox * loss_bbox
            + self.loss_lambda_bbox_giou * loss_bbox_giou
            + self.loss_lambda_dino * loss_dino
        )
        metrics = {
            "loss_object_bbox": self.loss_lambda_bbox * warmup * float(loss_bbox.detach().item()),
            "loss_object_bbox_giou": self.loss_lambda_bbox_giou * warmup * float(loss_bbox_giou.detach().item()),
            "loss_object_dino": self.loss_lambda_dino * warmup * float(loss_dino.detach().item()),
            "loss_object_total": float(weighted.detach().item()),
            "object_loss_warmup": float(warmup),
        }
        return weighted, metrics

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        if self.action_only_video_context:
            return self._training_loss_action_only_video_context(inputs)

        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        object_targets = inputs["object_targets"]
        collect_object_readouts = self._should_collect_object_readouts(object_targets)

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
            video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            collect_object_readouts=collect_object_readouts,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2) # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        object_loss, object_metrics = self._compute_object_losses(
            object_readouts=tokens_out.get("object_readouts"),
            object_targets=object_targets,
        )
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action + object_loss
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        loss_dict.update(object_metrics)
        return loss_total, loss_dict

    def _training_loss_action_only_video_context(self, inputs):
        first_frame_latents = inputs["first_frame_latents"]
        if first_frame_latents is None:
            raise ValueError("Action-only training requires `first_frame_latents`.")
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        object_targets = inputs["object_targets"]
        collect_object_readouts = self._should_collect_object_readouts(object_targets)
        batch_size = int(action.shape[0])

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        if self.video_condition_mode in {"predicted_latent_cache", "predicted_ft_trajectory_cache"}:
            video_cache_kwargs = {
                "first_frame_latents": first_frame_latents,
                "context": context,
                "context_mask": context_mask,
                "num_video_frames": int(inputs["num_video_frames"]),
                "fuse_vae_embedding_in_latents": inputs["fuse_vae_embedding_in_latents"],
                "action_seq_len": int(action_pre["tokens"].shape[1]),
                "collect_object_readouts": collect_object_readouts,
            }
            if self.video_condition_mode == "predicted_ft_trajectory_cache":
                video_cache_kwargs["clean_video_latents"] = inputs["input_latents"]
            prepared_video = self._prepare_action_video_cache(
                training=True,
                **video_cache_kwargs,
            )
            action_tokens = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=prepared_video["video_kv_cache"],
                attention_mask=prepared_video["action_attention_mask"],
                video_seq_len=int(prepared_video["action_video_seq_len"]),
            )
            tokens_out = {
                "video": prepared_video["video_tokens"],
                "action": action_tokens,
            }
            if collect_object_readouts:
                tokens_out["object_readouts"] = prepared_video.get("object_readouts")
        else:
            video_condition_latents = self._build_action_video_condition_latents(
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                num_video_frames=int(inputs["num_video_frames"]),
                fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            )
            timestep_video = torch.zeros(
                (video_condition_latents.shape[0],),
                dtype=video_condition_latents.dtype,
                device=self.device,
            )
            video_pre = self.video_expert.pre_dit(
                x=video_condition_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            )

            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_pre["tokens"].shape[1],
                action_seq_len=action_pre["tokens"].shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
                video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
            )
            expected_total = int(video_pre["tokens"].shape[1] + action_pre["tokens"].shape[1])
            if attention_mask.shape != (expected_total, expected_total):
                raise ValueError(
                    "Action-only MoT mask shape mismatch: "
                    f"mask={tuple(attention_mask.shape)} expected=({expected_total}, {expected_total})."
                )

            if self.mot_video_kv_merge_enabled:
                prefill = self.mot.prefill_video_cache(
                    video_tokens=video_pre["tokens"],
                    video_freqs=video_pre["freqs"],
                    video_t_mod=video_pre["t_mod"],
                    video_context_payload={
                        "context": video_pre["context"],
                        "mask": video_pre["context_mask"],
                    },
                    video_attention_mask=attention_mask[: video_pre["tokens"].shape[1], : video_pre["tokens"].shape[1]],
                    kv_merge_config=self._video_kv_merge_config_for_prefill(video_pre),
                    collect_object_readouts=collect_object_readouts,
                )
                video_kv_cache = prefill["kv_cache"]
                action_video_seq_len = int(video_kv_cache[0]["k"].shape[1])
                action_attention_mask = self._action_cache_attention_mask(
                    video_seq_len=action_video_seq_len,
                    action_seq_len=action_pre["tokens"].shape[1],
                    device=video_pre["tokens"].device,
                )
                action_tokens = self.mot.forward_action_with_video_cache(
                    action_tokens=action_pre["tokens"],
                    action_freqs=action_pre["freqs"],
                    action_t_mod=action_pre["t_mod"],
                    action_context_payload={
                        "context": action_pre["context"],
                        "mask": action_pre["context_mask"],
                    },
                    video_kv_cache=video_kv_cache,
                    attention_mask=action_attention_mask,
                    video_seq_len=action_video_seq_len,
                )
                tokens_out = {
                    "video": prefill["video_tokens"],
                    "action": action_tokens,
                }
                if collect_object_readouts:
                    tokens_out["object_readouts"] = prefill.get("object_readouts")
            else:
                tokens_out = self.mot(
                    embeds_all={
                        "video": video_pre["tokens"],
                        "action": action_pre["tokens"],
                    },
                    attention_mask=attention_mask,
                    freqs_all={
                        "video": video_pre["freqs"],
                        "action": action_pre["freqs"],
                    },
                    context_all={
                        "video": {
                            "context": video_pre["context"],
                            "mask": video_pre["context_mask"],
                        },
                        "action": {
                            "context": action_pre["context"],
                            "mask": action_pre["context_mask"],
                        },
                    },
                    t_mod_all={
                        "video": video_pre["t_mod"],
                        "action": action_pre["t_mod"],
                    },
                    collect_object_readouts=collect_object_readouts,
                )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        loss_video = torch.zeros((), device=self.device, dtype=torch.float32)
        if self.action_only_video_loss:
            if self.video_condition_mode not in {"predicted_latent_cache", "predicted_ft_trajectory_cache"}:
                raise ValueError(
                    "`loss.action_only_video_loss=true` currently requires "
                    "a predicted video-cache condition mode."
                )
            input_latents = inputs["input_latents"]
            if input_latents is None:
                raise ValueError(
                    "`loss.action_only_video_loss=true` requires full video latents in `build_inputs`."
                )
            target_video = self.train_video_scheduler.training_target(
                input_latents,
                prepared_video["video_target_noise"],
                prepared_video["timestep_video"],
            )
            pred_video = prepared_video["pred_video_flow"]
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]
            loss_video_per_sample = self._compute_video_loss_per_sample(
                pred_video=pred_video,
                target_video=target_video,
                image_is_pad=inputs["image_is_pad"],
                include_initial_video_step=False,
            )
            loss_video = loss_video_per_sample.mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        object_loss, object_metrics = self._compute_object_losses(
            object_readouts=tokens_out.get("object_readouts"),
            object_targets=object_targets,
        )
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action + object_loss
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "video_condition_num_steps": float(prepared_video["trajectory_num_steps"]),
        }
        loss_dict.update(object_metrics)
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def _infer_video_then_action_with_cache(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        infer_timesteps_video: torch.Tensor,
        infer_deltas_video: torch.Tensor,
        infer_timesteps_action: torch.Tensor,
        infer_deltas_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_video_steps = len(infer_timesteps_video)
        if num_video_steps == 0 or num_video_steps != len(infer_deltas_video):
            raise ValueError("Sequential video timesteps and deltas must have equal nonzero lengths.")

        def prepare_video(timestep: torch.Tensor) -> tuple[dict, torch.Tensor]:
            video_pre = self.video_expert.pre_dit(
                x=latents_video,
                timestep=timestep.reshape(1).to(device=self.device, dtype=latents_video.dtype),
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
                video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
            )
            return video_pre, attention_mask

        def prefill(video_pre: dict, attention_mask: torch.Tensor, *, cache_for_action: bool):
            video_seq_len = int(video_pre["tokens"].shape[1])
            return self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                kv_merge_config=self._video_kv_merge_config_for_prefill(video_pre) if cache_for_action else None,
                return_video_tokens=True,
            )

        video_kv_cache = None
        for step_index, (timestep_video, delta_video) in enumerate(zip(infer_timesteps_video, infer_deltas_video)):
            video_pre, attention_mask = prepare_video(timestep_video)
            is_last_step = step_index == num_video_steps - 1
            video_out = prefill(video_pre, attention_mask, cache_for_action=is_last_step)
            if is_last_step:
                # Reuse this denoising forward's layerwise K/V, before its latent update.
                video_kv_cache = video_out["kv_cache"]
            pred_video = self.video_expert.post_dit(video_out["video_tokens"], video_pre)
            latents_video = self.infer_video_scheduler.step(pred_video, delta_video, latents_video)
            latents_video[:, :, 0:1] = first_frame_latents
            del video_out

        if not video_kv_cache:
            raise ValueError("Last video denoising forward returned an empty K/V cache.")
        video_seq_len = int(video_kv_cache[0]["k"].shape[1])
        if self.mot_video_kv_merge_enabled:
            attention_mask = self._action_cache_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                device=latents_video.device,
            )
        for timestep_action, delta_action in zip(infer_timesteps_action, infer_deltas_action):
            pred_action = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action.reshape(1).to(device=self.device, dtype=latents_action.dtype),
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            latents_action = self.infer_action_scheduler.step(pred_action, delta_action, latents_action)
        return latents_video, latents_action

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        video_num_inference_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        sequential_video_then_action: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            if (
                video_num_inference_steps is not None
                and int(video_num_inference_steps) != int(num_inference_steps)
            ):
                raise ValueError(
                    "`test_action_with_infer_action=True` cannot compare inference paths "
                    "when video and action use different step counts."
                )
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                num_video_frames=num_video_frames,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]

        if video_num_inference_steps is None:
            video_num_inference_steps = int(num_inference_steps)
        else:
            video_num_inference_steps = int(video_num_inference_steps)
        if int(num_inference_steps) <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}")
        if video_num_inference_steps <= 0 or video_num_inference_steps > int(num_inference_steps):
            raise ValueError(
                "`video_num_inference_steps` must be in "
                f"[1, {int(num_inference_steps)}], got {video_num_inference_steps}"
            )
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=video_num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        if sequential_video_then_action:
            latents_video, latents_action = self._infer_video_then_action_with_cache(
                latents_video=latents_video,
                latents_action=latents_action,
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                infer_timesteps_video=infer_timesteps_video,
                infer_deltas_video=infer_deltas_video,
                infer_timesteps_action=infer_timesteps_action,
                infer_deltas_action=infer_deltas_action,
            )
        elif video_num_inference_steps == int(num_inference_steps):
            for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
                infer_timesteps_video,
                infer_deltas_video,
                infer_timesteps_action,
                infer_deltas_action,
            ):
                timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
                timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

                pred_video, pred_action = self._predict_joint_noise(
                    latents_video=latents_video,
                    latents_action=latents_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    gt_action=action,
                )
                latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
                latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
                latents_video[:, :, 0:1] = first_frame_latents.clone()
        else:
            # Run the joint path while video is denoising, then cache the
            # frozen video tokens for the remaining action-only steps.
            video_kv_cache = None
            action_attention_mask = None
            action_video_seq_len = None
            for step_index, (step_t_action, step_delta_action) in enumerate(
                zip(infer_timesteps_action, infer_deltas_action)
            ):
                timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
                if step_index < video_num_inference_steps:
                    step_t_video = infer_timesteps_video[step_index]
                    step_delta_video = infer_deltas_video[step_index]
                    timestep_video = step_t_video.unsqueeze(0).to(
                        dtype=latents_video.dtype,
                        device=self.device,
                    )
                    pred_video, pred_action = self._predict_joint_noise(
                        latents_video=latents_video,
                        latents_action=latents_action,
                        timestep_video=timestep_video,
                        timestep_action=timestep_action,
                        context=context,
                        context_mask=context_mask,
                        fuse_vae_embedding_in_latents=fuse_flag,
                        gt_action=action,
                    )
                    latents_video = self.infer_video_scheduler.step(
                        pred_video,
                        step_delta_video,
                        latents_video,
                    )
                    latents_action = self.infer_action_scheduler.step(
                        pred_action,
                        step_delta_action,
                        latents_action,
                    )
                    latents_video[:, :, 0:1] = first_frame_latents.clone()
                    continue

                if video_kv_cache is None:
                    timestep_video = torch.zeros(
                        (latents_video.shape[0],),
                        dtype=latents_video.dtype,
                        device=self.device,
                    )
                    video_pre = self.video_expert.pre_dit(
                        x=latents_video,
                        timestep=timestep_video,
                        context=context,
                        context_mask=context_mask,
                        action=None,
                        fuse_vae_embedding_in_latents=fuse_flag,
                    )
                    video_seq_len = int(video_pre["tokens"].shape[1])
                    attention_mask = self._build_mot_attention_mask(
                        video_seq_len=video_seq_len,
                        action_seq_len=latents_action.shape[1],
                        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                        device=video_pre["tokens"].device,
                        video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
                    )
                    video_kv_cache = self.mot.prefill_video_cache(
                        video_tokens=video_pre["tokens"],
                        video_freqs=video_pre["freqs"],
                        video_t_mod=video_pre["t_mod"],
                        video_context_payload={
                            "context": video_pre["context"],
                            "mask": video_pre["context_mask"],
                        },
                        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                        kv_merge_config=self._video_kv_merge_config_for_prefill(video_pre),
                    )
                    action_video_seq_len = int(video_kv_cache[0]["k"].shape[1]) if video_kv_cache else video_seq_len
                    action_attention_mask = (
                        self._action_cache_attention_mask(
                            video_seq_len=action_video_seq_len,
                            action_seq_len=latents_action.shape[1],
                            device=video_pre["tokens"].device,
                        )
                        if self.mot_video_kv_merge_enabled
                        else attention_mask
                    )

                pred_action = self._predict_action_noise_with_cache(
                    latents_action=latents_action,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    video_kv_cache=video_kv_cache,
                    attention_mask=action_attention_mask,
                    video_seq_len=action_video_seq_len,
                )
                latents_action = self.infer_action_scheduler.step(
                    pred_action,
                    step_delta_action,
                    latents_action,
                )

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        video_attention_mask_mode = str(getattr(self.video_expert, "video_attention_mask_mode", ""))
        allowed_infer_action_masks = {"first_frame_causal", "object_prefix_current_frame_only"}
        if video_attention_mask_mode not in allowed_infer_action_masks:
            raise ValueError(
                "`infer_action` requires video_attention_mask_mode in "
                f"{sorted(allowed_infer_action_masks)}, got {video_attention_mask_mode!r}."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
        if self.use_predicted_future_latent_condition:
            if num_video_frames is None:
                raise ValueError(
                    "`infer_action` requires `num_video_frames` when "
                    "`use_predicted_future_latent_condition=true`."
                )
            checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, int(num_video_frames))
            if (checked_h, checked_w) != (height, width):
                raise ValueError(
                    f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
                )
            if checked_t != int(num_video_frames):
                raise ValueError(f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}")

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        video_condition_generator = None
        if self.use_predicted_future_latent_condition:
            video_condition_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        if self.video_condition_mode in {"predicted_latent_cache", "predicted_ft_trajectory_cache"}:
            prepared_video = self._prepare_action_video_cache(
                training=False,
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                num_video_frames=1 if num_video_frames is None else int(num_video_frames),
                fuse_vae_embedding_in_latents=fuse_flag,
                action_seq_len=int(latents_action.shape[1]),
                collect_object_readouts=False,
                generator=video_condition_generator,
                rand_device=rand_device,
            )
            video_kv_cache = prepared_video["video_kv_cache"]
            action_attention_mask = prepared_video["action_attention_mask"]
            action_video_seq_len = int(prepared_video["action_video_seq_len"])
        else:
            video_condition_latents = self._build_action_video_condition_latents(
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                num_video_frames=1 if num_video_frames is None else int(num_video_frames),
                fuse_vae_embedding_in_latents=fuse_flag,
                generator=video_condition_generator,
                rand_device=rand_device,
            )
            timestep_video = torch.zeros(
                (video_condition_latents.shape[0],),
                dtype=video_condition_latents.dtype,
                device=self.device,
            )
            video_pre = self.video_expert.pre_dit(
                x=video_condition_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
                video_object_token_count=int(video_pre["meta"].get("object_token_count", 0)),
            )
            video_kv_cache = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                kv_merge_config=self._video_kv_merge_config_for_prefill(video_pre),
            )
            action_attention_mask = attention_mask
            action_video_seq_len = video_seq_len
            if self.mot_video_kv_merge_enabled:
                if not video_kv_cache:
                    raise ValueError("Video K/V cache is empty after prefill.")
                action_video_seq_len = int(video_kv_cache[0]["k"].shape[1])
                action_attention_mask = self._action_cache_attention_mask(
                    video_seq_len=action_video_seq_len,
                    action_seq_len=latents_action.shape[1],
                    device=video_pre["tokens"].device,
                )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=action_attention_mask,
                video_seq_len=action_video_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, strict: bool = True):
        payload = torch.load(path, map_location="cpu")
        if "mot" in payload:
            load_result = self.mot.load_state_dict(payload["mot"], strict=strict)
            if not strict:
                missing = list(load_result.missing_keys)
                unexpected = list(load_result.unexpected_keys)
                if missing or unexpected:
                    logger.warning(
                        "Loaded `mot` checkpoint with strict=False. Missing=%s Unexpected=%s",
                        missing,
                        unexpected,
                    )
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
