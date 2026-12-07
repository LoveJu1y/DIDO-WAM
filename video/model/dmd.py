import torch.nn.functional as F
from typing import Optional, Tuple
import torch

from model.base import SelfForcingModel
from model.object_aware import compute_object_aware_loss, compute_object_gripper_v2_loss
from utils.dataset import masks_like

class DMD(SelfForcingModel):
    def __init__(self, args, device):
        """
        Initialize the DMD (Distribution Matching Distillation) module.
        This class is self-contained and compute generator and fake score losses
        in the forward pass.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.num_training_frames = getattr(args, "num_training_frames", 21)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # this will be init later with fsdp-wrapped modules
        self.inference_pipeline = None

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)
        self.score_timestep_list = None
        self.score_timestep_probs = None
        score_timestep_list = getattr(args, "score_timestep_list", None)
        if score_timestep_list is not None and len(score_timestep_list) > 0:
            step_list = torch.tensor(score_timestep_list, dtype=torch.long)
            if getattr(args, "warp_score_timestep", getattr(args, "warp_denoising_step", False)):
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                step_list = timesteps[1000 - step_list]
            self.score_timestep_list = step_list.to(device=device, dtype=torch.float32)

            score_timestep_probs = getattr(args, "score_timestep_probs", None)
            if score_timestep_probs is not None:
                probs = torch.as_tensor(score_timestep_probs, device=device, dtype=torch.float32)
                if probs.numel() != self.score_timestep_list.numel():
                    raise ValueError(
                        "`score_timestep_probs` must have the same length as `score_timestep_list`: "
                        f"got {probs.numel()} vs {self.score_timestep_list.numel()}"
                    )
                prob_sum = probs.sum()
                if not torch.isfinite(prob_sum) or prob_sum <= 0:
                    raise ValueError("`score_timestep_probs` must contain finite positive weights.")
                self.score_timestep_probs = probs / prob_sum

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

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
        raw_frames = roi_mask.shape[1]
        pooled_frames = []
        for index in range(latent_frames):
            start = int(index * raw_frames / latent_frames)
            end = int((index + 1) * raw_frames / latent_frames)
            end = min(raw_frames, max(end, start + 1))
            pooled_frames.append(roi_mask[:, start:end].amax(dim=1))
        roi_mask = torch.stack(pooled_frames, dim=1)

        mask_shape = roi_mask.shape[:2]
        roi_mask = F.adaptive_max_pool2d(
            roi_mask.flatten(0, 1).unsqueeze(1),
            output_size=(latent_h, latent_w),
        ).squeeze(1).unflatten(0, mask_shape)
        roi_mask = (roi_mask > 0).to(dtype=torch.float32)

        dilate = int(getattr(self.args, "roi_mask_dilate", 0) or 0)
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

    def _compute_roi_mse_loss(
        self,
        pred_latent: torch.Tensor,
        clean_latent: torch.Tensor,
        roi_mask: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, dict]:
        use_roi_mse = bool(getattr(self.args, "lambda_roi_mse", 0.0) > 0) and roi_mask is not None
        mse = F.mse_loss(pred_latent[:, 1:].float(), clean_latent[:, 1:].float(), reduction="none")

        roi_mask_mean = 0.0
        if use_roi_mse:
            roi_latent_mask = self._prepare_roi_latent_mask(
                roi_mask=roi_mask,
                latent_frames=clean_latent.shape[1],
                latent_h=clean_latent.shape[-2],
                latent_w=clean_latent.shape[-1],
            )
            roi_latent_mask = roi_latent_mask[:, 1:].unsqueeze(2)
            roi_mask_mean = float(roi_latent_mask.detach().float().mean().item())
            total_weight = roi_latent_mask.float()
            roi_mse_loss = (mse * total_weight).sum() / total_weight.expand_as(mse).sum().clamp_min(1e-6)
        else:
            roi_mse_loss = mse.mean()

        return roi_mse_loss, {
            "roi_mse_loss": float(roi_mse_loss.detach().item()),
            "roi_mse_enabled": float(use_roi_mse),
            "roi_mask_mean": roi_mask_mean,
        }

    def _sample_score_timestep(
        self,
        min_timestep: int,
        max_timestep: int,
        batch_size: int,
        num_frame: int,
    ) -> torch.Tensor:
        if self.score_timestep_list is not None:
            if self.score_timestep_probs is None:
                step_indices = torch.randint(
                    low=0,
                    high=self.score_timestep_list.numel(),
                    size=(batch_size,),
                    device=self.device,
                    dtype=torch.long,
                )
            else:
                step_indices = torch.multinomial(self.score_timestep_probs, batch_size, replacement=True)
            sampled_steps = self.score_timestep_list.index_select(0, step_indices)
            return sampled_steps.unsqueeze(1).repeat(1, num_frame).to(device=self.device, dtype=self.dtype)

        timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            batch_size,
            num_frame,
            self.num_frame_per_block,
            uniform_timestep=True,
        )
        if self.timestep_shift > 1:
            timestep = self.timestep_shift * (timestep / 1000) / (
                1 + (self.timestep_shift - 1) * (timestep / 1000)
            ) * 1000
        return timestep.clamp(self.min_step, self.max_step)

    def _compute_kl_grad(
        self, noisy_image_or_video: torch.Tensor,
        estimated_clean_image_or_video: torch.Tensor,
        timestep: torch.Tensor,
        conditional_dict: dict, unconditional_dict: dict,
        normalization: bool = True,
        clip_fea = None,
        y = None,
        wan22_image_latent = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the KL grad (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - noisy_image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - estimated_clean_image_or_video: a tensor with shape [B, F, C, H, W] representing the estimated clean image or video.
            - timestep: a tensor with shape [B, F] containing the randomly generated timestep.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - normalization: a boolean indicating whether to normalize the gradient.
        Output:
            - kl_grad: a tensor representing the KL grad.
            - kl_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        if "2.2" in self.generator.model_name:
            mask1, mask2 = masks_like(noisy_image_or_video, zero=True)
            mask2 = torch.stack(mask2, dim=0) # torch.Size([1, 31, 48, 44, 80])
            noisy_image_or_video = (1. - mask2) * wan22_image_latent + mask2 * noisy_image_or_video
            noisy_image_or_video = noisy_image_or_video.to(self.device, dtype=self.dtype)

            wan22_input_timestep = self.generator.build_wan22_timestep(mask2, timestep[:, 0].to(self.dtype))
            self._debug_log(
                f"_compute_kl_grad wan22 prep: "
                f"noisy_shape={tuple(noisy_image_or_video.shape)}, "
                f"mask2_shape={tuple(mask2.shape)}, "
                f"wan22_input_timestep_shape={tuple(wan22_input_timestep.shape)}, "
                f"wan22_image_latent_shape={tuple(wan22_image_latent.shape)}"
            )
        else:
            mask1, mask2 = None, None
            wan22_input_timestep = None

        # Step 1: Compute the fake score
        _, pred_fake_image_cond = self.fake_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clip_fea=clip_fea,
            y=y,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
        )

        if self.fake_guidance_scale != 0.0:
            _, pred_fake_image_uncond = self.fake_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=unconditional_dict,
                timestep=timestep,
                clip_fea=clip_fea,
                y=y,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
            )
            pred_fake_image = pred_fake_image_cond + (
                pred_fake_image_cond - pred_fake_image_uncond
            ) * self.fake_guidance_scale
        else:
            pred_fake_image = pred_fake_image_cond

        # Step 2: Compute the real score
        # We compute the conditional and unconditional prediction
        # and add them together to achieve cfg (https://arxiv.org/abs/2207.12598)
        _, pred_real_image_cond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clip_fea=clip_fea,
            y=y,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
        )

        _, pred_real_image_uncond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=unconditional_dict,
            timestep=timestep,
            clip_fea=clip_fea,
            y=y,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
        )

        pred_real_image = pred_real_image_cond + (
            pred_real_image_cond - pred_real_image_uncond
        ) * self.real_guidance_scale

        # Step 3: Compute the DMD gradient (DMD paper eq. 7).
        grad = (pred_fake_image - pred_real_image)

        # TODO: Change the normalizer for causal teacher
        if normalization:
            # Step 4: Gradient normalization (DMD paper eq. 8).
            p_real = (estimated_clean_image_or_video - pred_real_image)
            normalizer = torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True)
            grad = grad / normalizer
        grad = torch.nan_to_num(grad)

        return grad, {
            "dmdtrain_gradient_norm": torch.mean(torch.abs(grad)).detach(),
            "timestep": timestep.detach()
        }

    def compute_distribution_matching_loss(
        self,
        image_or_video: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        gradient_mask: Optional[torch.Tensor] = None,
        denoised_timestep_from: int = 0,
        denoised_timestep_to: int = 0,
        clip_fea: torch.Tensor = None,
        y: torch.Tensor = None,
        wan22_image_latent: torch.Tensor = None,
        roi_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the DMD loss (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - gradient_mask: a boolean tensor with the same shape as image_or_video indicating which pixels to compute loss .
        Output:
            - dmd_loss: a scalar tensor representing the DMD loss.
            - dmd_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        original_latent = image_or_video
        self._debug_log(
            f"compute_distribution_matching_loss input: "
            f"image_or_video_shape={tuple(image_or_video.shape)}"
        )

        batch_size, num_frame = image_or_video.shape[:2]

        with torch.no_grad():
            # Step 1: Sample the score timestep and corresponding noise.
            min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
            max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
            timestep = self._sample_score_timestep(
                min_timestep=min_timestep,
                max_timestep=max_timestep,
                batch_size=batch_size,
                num_frame=num_frame,
            )

            noise = torch.randn_like(image_or_video)
            noisy_latent = self.scheduler.add_noise(
                image_or_video.flatten(0, 1),
                noise.flatten(0, 1),
                timestep.flatten(0, 1)
            ).detach().unflatten(0, (batch_size, num_frame))

            # Step 2: Compute the KL grad
            grad, dmd_log_dict = self._compute_kl_grad(
                noisy_image_or_video=noisy_latent,
                estimated_clean_image_or_video=original_latent,
                timestep=timestep,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clip_fea=clip_fea,
                y=y,
                wan22_image_latent=wan22_image_latent,
            )

        target = (original_latent.double() - grad.double()).detach()
        mse = F.mse_loss(original_latent.double(), target, reduction="none")
        use_roi_dmd_weight = bool(getattr(self.args, "use_roi_dmd_weight", False)) and roi_mask is not None
        roi_dmd_mask_mean = 0.0
        if use_roi_dmd_weight:
            roi_latent_mask = self._prepare_roi_latent_mask(
                roi_mask=roi_mask,
                latent_frames=original_latent.shape[1],
                latent_h=original_latent.shape[-2],
                latent_w=original_latent.shape[-1],
            )
            roi_dmd_mask_mean = float(roi_latent_mask[:, 1:].detach().float().mean().item())
            background_weight = float(getattr(self.args, "roi_dmd_background_weight", 1.0))
            foreground_weight = float(getattr(self.args, "roi_dmd_foreground_weight", 1.0))
            roi_weight = background_weight * (1.0 - roi_latent_mask) + foreground_weight * roi_latent_mask
            roi_weight[:, :1] = 0.0
            total_weight = roi_weight.unsqueeze(2).double()
            if gradient_mask is not None:
                total_weight = total_weight * gradient_mask.double()
            dmd_loss = 0.5 * (mse * total_weight).sum() / total_weight.expand_as(mse).sum().clamp_min(1e-6)
        else:
            if gradient_mask is not None:
                dmd_loss = 0.5 * F.mse_loss(original_latent.double(
                )[gradient_mask], target[gradient_mask], reduction="mean")
            else:
                dmd_loss = 0.5 * mse.mean()
        dmd_log_dict.update({
            "roi_dmd_enabled": float(use_roi_dmd_weight),
            "roi_dmd_mask_mean": roi_dmd_mask_mean,
            "roi_dmd_background_weight": float(getattr(self.args, "roi_dmd_background_weight", 1.0)) if use_roi_dmd_weight else 0.0,
            "roi_dmd_foreground_weight": float(getattr(self.args, "roi_dmd_foreground_weight", 1.0)) if use_roi_dmd_weight else 0.0,
        })
        return dmd_loss, dmd_log_dict

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        clip_fea: torch.Tensor = None,
        y: torch.Tensor = None,
        wan22_image_latent: torch.Tensor = None,
        roi_mask: torch.Tensor = None,
        object_bbox: torch.Tensor = None,
        object_dino_tokens: torch.Tensor = None,
        object_bbox_traj: torch.Tensor = None,
        gripper_bbox_traj: torch.Tensor = None,
        global_step: int = 0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and compute the DMD loss.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - generator_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        use_object_aware = bool(getattr(self.args, "object_aware", False))
        object_aware_version = str(getattr(self.args, "object_aware_version", "v1_frame0_cache"))
        if use_object_aware and self.is_causal:
            raise NotImplementedError("object-aware DMD is currently implemented for bidirectional Wan2.2 generators only")

        # Step 1: Unroll generator to obtain fake videos
        generator_output = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent,
            clip_fea=clip_fea,
            y=y,
            wan22_image_latent=wan22_image_latent,
            return_object_outputs=use_object_aware,
            object_prefix_current_frame_only=use_object_aware and object_aware_version == "v2_densebbox",
        )
        if use_object_aware:
            pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to, object_outputs = generator_output
        else:
            pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to = generator_output
            object_outputs = None

        # Step 2: Compute the DMD loss
        dmd_loss, dmd_log_dict = self.compute_distribution_matching_loss(
            image_or_video=pred_image,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=denoised_timestep_from,
            denoised_timestep_to=denoised_timestep_to,
            clip_fea=clip_fea,
            y=y,
            wan22_image_latent=wan22_image_latent,
            roi_mask=roi_mask,
        )

        lambda_roi_mse = float(getattr(self.args, "lambda_roi_mse", 0.0) or 0.0)
        if lambda_roi_mse > 0:
            if clean_latent is None:
                raise ValueError("clean_latent is required when lambda_roi_mse > 0")
            roi_mse_loss, roi_mse_log_dict = self._compute_roi_mse_loss(
                pred_latent=pred_image,
                clean_latent=clean_latent,
                roi_mask=roi_mask,
            )
        else:
            roi_mse_loss = dmd_loss.new_zeros(())
            roi_mse_log_dict = {
                "roi_mse_loss": 0.0,
                "roi_mse_enabled": 0.0,
                "roi_mask_mean": 0.0,
            }
        total_loss = dmd_loss + lambda_roi_mse * roi_mse_loss
        dmd_log_dict.update(roi_mse_log_dict)
        dmd_log_dict["lambda_roi_mse"] = lambda_roi_mse

        if use_object_aware:
            object_loss_warmup_steps = int(getattr(self.args, "object_loss_warmup_steps_dmd", 0) or 0)
            if object_loss_warmup_steps > 0:
                object_loss_warmup_scale = min(float(global_step) / float(object_loss_warmup_steps), 1.0)
            else:
                object_loss_warmup_scale = 1.0
            if object_aware_version == "v2_densebbox":
                if object_bbox_traj is None or gripper_bbox_traj is None:
                    raise ValueError("V2 object-aware DMD requires `object_bbox_traj` and `gripper_bbox_traj`")
                lambda_object_bbox = float(getattr(self.args, "lambda_object_bbox_dmd", 0.05)) * object_loss_warmup_scale
                lambda_gripper_bbox = float(getattr(self.args, "lambda_gripper_bbox_dmd", 0.05)) * object_loss_warmup_scale
                lambda_dino = float(getattr(self.args, "lambda_dino_v2_dmd", 0.0)) * object_loss_warmup_scale
                if object_dino_tokens is None:
                    lambda_dino = 0.0
                object_loss, object_log_dict = compute_object_gripper_v2_loss(
                    object_outputs=object_outputs,
                    target_object_bbox_traj=object_bbox_traj.to(device=self.device),
                    target_gripper_bbox_traj=gripper_bbox_traj.to(device=self.device),
                    target_dino_tokens=object_dino_tokens.to(device=self.device) if object_dino_tokens is not None else None,
                    lambda_object_bbox=lambda_object_bbox,
                    lambda_gripper_bbox=lambda_gripper_bbox,
                    lambda_bbox_giou=float(getattr(self.args, "lambda_bbox_giou", 0.5)),
                    lambda_dino=lambda_dino,
                )
                dmd_log_dict["lambda_object_bbox_dmd_effective"] = lambda_object_bbox
                dmd_log_dict["lambda_gripper_bbox_dmd_effective"] = lambda_gripper_bbox
                dmd_log_dict["lambda_dino_v2_dmd_effective"] = lambda_dino
            else:
                if object_bbox is None or object_dino_tokens is None:
                    raise ValueError("object-aware DMD requires `object_bbox` and `object_dino_tokens`")
                lambda_bbox = float(getattr(self.args, "lambda_bbox_dmd", 0.05)) * object_loss_warmup_scale
                lambda_dino = float(getattr(self.args, "lambda_dino_dmd", 0.02)) * object_loss_warmup_scale
                object_loss, object_log_dict = compute_object_aware_loss(
                    object_outputs=object_outputs,
                    target_bbox=object_bbox.to(device=self.device),
                    target_dino_tokens=object_dino_tokens.to(device=self.device),
                    lambda_bbox=lambda_bbox,
                    lambda_dino=lambda_dino,
                    lambda_giou=float(getattr(self.args, "lambda_bbox_giou", 1.0)),
                )
                dmd_log_dict["lambda_bbox_dmd_effective"] = lambda_bbox
                dmd_log_dict["lambda_dino_dmd_effective"] = lambda_dino
            total_loss = total_loss + object_loss
            dmd_log_dict["object_loss_enabled"] = 1.0
            dmd_log_dict["object_loss_warmup_scale_dmd"] = object_loss_warmup_scale
            dmd_log_dict.update(object_log_dict)
        else:
            dmd_log_dict["object_loss_enabled"] = 0.0

        del pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to

        return total_loss, dmd_log_dict

    def critic_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        clip_fea: torch.Tensor = None,
        y: torch.Tensor = None,
        wan22_image_latent: torch.Tensor = None,
        roi_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and train the critic with generated samples.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - critic_log_dict: a dictionary containing the intermediate tensors for logging.
        """

        # Step 1: Run generator on backward simulated noisy input
        with torch.no_grad():
            generated_image, _, denoised_timestep_from, denoised_timestep_to = self._run_generator(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                initial_latent=initial_latent,
                clip_fea=clip_fea,
                y=y,
                wan22_image_latent=wan22_image_latent,
            )

        # Step 2: Compute the fake prediction
        min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
        max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
        critic_timestep = self._sample_score_timestep(
            min_timestep=min_timestep,
            max_timestep=max_timestep,
            batch_size=image_or_video_shape[0],
            num_frame=image_or_video_shape[1],
        )

        critic_noise = torch.randn_like(generated_image)
        noisy_generated_image = self.scheduler.add_noise(
            generated_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])
        
        if "2.2" in self.generator.model_name:
            mask1, mask2 = masks_like(noisy_generated_image, zero=True)
            mask2 = torch.stack(mask2, dim=0)
            noisy_generated_image = (1. - mask2) * wan22_image_latent + mask2 * noisy_generated_image
            noisy_generated_image = noisy_generated_image.to(self.device, dtype=self.dtype)

            wan22_input_timestep = self.generator.build_wan22_timestep(mask2, critic_timestep[:, 0].to(self.dtype))
        else:
            mask1, mask2 = None, None
            wan22_input_timestep = None

        flow_pred, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_generated_image,
            conditional_dict=conditional_dict,
            timestep=critic_timestep,
            clip_fea=clip_fea,
            y=y,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
        )

        # Step 3: Compute the denoising loss for the fake critic
        if self.args.denoising_loss_type == "flow":
            pred_fake_noise = None
        elif self.args.denoising_loss_type == "noise":
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            ).unflatten(0, image_or_video_shape[:2])
        else:
            flow_pred = None
            pred_fake_noise = None

        denoising_loss = self.denoising_loss_func(
            x=generated_image.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred,
        )

        # Step 5: Debugging Log
        critic_log_dict = {
            "critic_timestep": critic_timestep.detach()
        }

        return denoising_loss, critic_log_dict
