#!/usr/bin/env python3
"""Smoke DIDO V2 object/gripper loss plumbing without loading Wan/VAE weights."""

import torch

from dido.models.wan22.dido import DIDO


class DummyVideoExpert:
    object_aware_version = "v2_densebbox"


def main() -> None:
    batch = 2
    model = object.__new__(DIDO)
    model.video_expert = DummyVideoExpert()
    model.device = torch.device("cpu")
    model.loss_lambda_bbox = 0.0
    model.loss_lambda_dino = 0.0
    model.loss_lambda_bbox_giou = 0.5
    model.loss_lambda_object_bbox_v2 = 0.05
    model.loss_lambda_gripper_bbox_v2 = 0.07
    model.loss_lambda_dino_v2 = 0.02
    model.object_loss_warmup_steps = 10
    model.current_train_step = 5
    model.require_object_targets = False

    object_outputs = {
        "version": "v2_densebbox",
        "object_bbox_traj": torch.full((batch, 33, 4), 0.45),
        "gripper_bbox_traj": torch.full((batch, 33, 4), 0.55),
        "dino_tokens": torch.zeros((batch, 4, 17, 1024)),
        "layers": (7, 14, 22, 29),
    }
    object_targets = {
        "bbox": None,
        "dino": torch.ones((batch, 4, 17, 1024)),
        "object_bbox_traj": torch.full((batch, 33, 4), 0.5),
        "gripper_bbox_traj": torch.full((batch, 33, 4), 0.5),
    }

    loss, metrics = model._compute_object_losses(
        object_readouts=object_outputs,
        object_targets=object_targets,
    )
    expected_keys = {
        "loss_object_v2",
        "loss_object_v2_object_bbox",
        "loss_object_v2_object_bbox_smooth_l1",
        "loss_object_v2_object_bbox_giou",
        "loss_object_v2_gripper_bbox",
        "loss_object_v2_gripper_bbox_smooth_l1",
        "loss_object_v2_gripper_bbox_giou",
        "loss_object_v2_dino",
        "loss_object_v2_dino_weighted",
        "lambda_object_bbox_ft_effective",
        "lambda_gripper_bbox_ft_effective",
        "lambda_dino_v2_ft_effective",
        "object_loss_warmup",
    }
    missing = expected_keys.difference(metrics)
    if missing:
        raise AssertionError(f"Missing V2 metric keys: {sorted(missing)}")
    if not torch.isfinite(loss):
        raise AssertionError("V2 object loss is not finite")
    if metrics["object_loss_warmup"] != 0.5:
        raise AssertionError(f"Bad warmup: {metrics['object_loss_warmup']}")
    if metrics["lambda_object_bbox_ft_effective"] != 0.025:
        raise AssertionError(f"Bad object lambda: {metrics['lambda_object_bbox_ft_effective']}")
    if metrics["lambda_gripper_bbox_ft_effective"] != 0.035:
        raise AssertionError(f"Bad gripper lambda: {metrics['lambda_gripper_bbox_ft_effective']}")
    if metrics["lambda_dino_v2_ft_effective"] != 0.01:
        raise AssertionError(f"Bad DINO lambda: {metrics['lambda_dino_v2_ft_effective']}")
    if abs(metrics["loss_object_v2_dino"] - 1.0) > 1e-6:
        raise AssertionError(f"Bad DINO L1: {metrics['loss_object_v2_dino']}")

    print({
        "loss": float(loss.detach().item()),
        "loss_object_v2": metrics["loss_object_v2"],
        "loss_object_v2_dino": metrics["loss_object_v2_dino"],
        "lambda_object_bbox_ft_effective": metrics["lambda_object_bbox_ft_effective"],
        "lambda_gripper_bbox_ft_effective": metrics["lambda_gripper_bbox_ft_effective"],
        "lambda_dino_v2_ft_effective": metrics["lambda_dino_v2_ft_effective"],
    })


if __name__ == "__main__":
    main()
