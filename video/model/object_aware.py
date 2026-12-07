import torch
import torch.nn.functional as F


def cxcywh_to_xyxy(boxes: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    w = w.clamp_min(eps)
    h = h.clamp_min(eps)
    return torch.stack(
        [
            cx - 0.5 * w,
            cy - 0.5 * h,
            cx + 0.5 * w,
            cy + 0.5 * h,
        ],
        dim=-1,
    ).clamp(0.0, 1.0)


def generalized_iou_loss(pred_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor) -> torch.Tensor:
    pred = cxcywh_to_xyxy(pred_cxcywh)
    target = cxcywh_to_xyxy(target_cxcywh)

    lt = torch.maximum(pred[..., :2], target[..., :2])
    rb = torch.minimum(pred[..., 2:], target[..., 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]

    pred_wh = (pred[..., 2:] - pred[..., :2]).clamp_min(0.0)
    target_wh = (target[..., 2:] - target[..., :2]).clamp_min(0.0)
    pred_area = pred_wh[..., 0] * pred_wh[..., 1]
    target_area = target_wh[..., 0] * target_wh[..., 1]
    union = (pred_area + target_area - inter).clamp_min(1e-6)
    iou = inter / union

    enclosing_lt = torch.minimum(pred[..., :2], target[..., :2])
    enclosing_rb = torch.maximum(pred[..., 2:], target[..., 2:])
    enclosing_wh = (enclosing_rb - enclosing_lt).clamp_min(0.0)
    enclosing_area = (enclosing_wh[..., 0] * enclosing_wh[..., 1]).clamp_min(1e-6)
    giou = iou - (enclosing_area - union) / enclosing_area
    return (1.0 - giou).mean()


def _require_shape(name: str, tensor: torch.Tensor, expected_tail: tuple[int, ...]) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(tensor.shape[-len(expected_tail):]) != expected_tail:
        raise ValueError(f"{name} must end with shape {expected_tail}, got {tuple(tensor.shape)}")


def _require_dino_shape(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 4:
        raise ValueError(f"{name} must have shape [B,4,T,D], got {tuple(tensor.shape)}")
    if tensor.shape[1] != 4:
        raise ValueError(f"{name} must contain 4 readout layers, got {tuple(tensor.shape)}")


def _trajectory_bbox_loss(
    name: str,
    pred_bbox: torch.Tensor,
    target_bbox: torch.Tensor,
    lambda_giou: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_shape(f"pred_{name}", pred_bbox, (33, 4))
    _require_shape(f"target_{name}", target_bbox, (33, 4))
    if pred_bbox.shape != target_bbox.shape:
        raise ValueError(
            f"{name} bbox trajectory shape mismatch: "
            f"pred={tuple(pred_bbox.shape)} target={tuple(target_bbox.shape)}"
        )
    target_bbox = target_bbox.to(device=pred_bbox.device, dtype=pred_bbox.dtype)
    smooth_l1 = F.smooth_l1_loss(pred_bbox.float(), target_bbox.float())
    giou = generalized_iou_loss(pred_bbox.float(), target_bbox.float())
    return smooth_l1 + float(lambda_giou) * giou, smooth_l1, giou


def compute_object_aware_loss(
    object_outputs: dict,
    target_bbox: torch.Tensor,
    target_dino_tokens: torch.Tensor,
    lambda_bbox: float = 1.0,
    lambda_dino: float = 1.0,
    lambda_giou: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred_bbox = object_outputs["bbox"]
    pred_dino_tokens = object_outputs["dino_tokens"]
    _require_shape("pred_bbox", pred_bbox, (4, 4))
    _require_shape("target_bbox", target_bbox, (4,))
    _require_dino_shape("pred_dino_tokens", pred_dino_tokens)
    _require_dino_shape("target_dino_tokens", target_dino_tokens)
    if pred_bbox.shape[0] != target_bbox.shape[0]:
        raise ValueError(f"bbox batch mismatch: {pred_bbox.shape[0]} vs {target_bbox.shape[0]}")
    if pred_dino_tokens.shape != target_dino_tokens.shape:
        raise ValueError(
            "DINO token shape mismatch: "
            f"pred={tuple(pred_dino_tokens.shape)} target={tuple(target_dino_tokens.shape)}"
        )

    target_bbox_by_layer = target_bbox.to(device=pred_bbox.device, dtype=pred_bbox.dtype).unsqueeze(1)
    target_bbox_by_layer = target_bbox_by_layer.expand_as(pred_bbox)
    target_dino_tokens = target_dino_tokens.to(device=pred_dino_tokens.device, dtype=pred_dino_tokens.dtype)

    bbox_smooth_l1 = F.smooth_l1_loss(pred_bbox.float(), target_bbox_by_layer.float())
    bbox_giou = generalized_iou_loss(pred_bbox.float(), target_bbox_by_layer.float())
    bbox_loss = bbox_smooth_l1 + float(lambda_giou) * bbox_giou
    dino_l1 = F.l1_loss(pred_dino_tokens.float(), target_dino_tokens.float())
    weighted_bbox = float(lambda_bbox) * bbox_loss
    weighted_dino = float(lambda_dino) * dino_l1
    total = weighted_bbox + weighted_dino

    log_dict = {
        "loss_object": total.detach(),
        "loss_object_bbox": bbox_loss.detach(),
        "loss_object_bbox_weighted": weighted_bbox.detach(),
        "loss_object_bbox_smooth_l1": bbox_smooth_l1.detach(),
        "loss_object_bbox_giou": bbox_giou.detach(),
        "loss_object_dino": dino_l1.detach(),
        "loss_object_dino_weighted": weighted_dino.detach(),
    }
    return total, log_dict


def compute_object_gripper_v2_loss(
    object_outputs: dict,
    target_object_bbox_traj: torch.Tensor,
    target_gripper_bbox_traj: torch.Tensor,
    target_dino_tokens: torch.Tensor | None = None,
    lambda_object_bbox: float = 0.05,
    lambda_gripper_bbox: float = 0.05,
    lambda_bbox_giou: float = 0.5,
    lambda_dino: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred_object_bbox = object_outputs["object_bbox_traj"]
    pred_gripper_bbox = object_outputs["gripper_bbox_traj"]

    object_loss, object_smooth_l1, object_giou = _trajectory_bbox_loss(
        name="object",
        pred_bbox=pred_object_bbox,
        target_bbox=target_object_bbox_traj,
        lambda_giou=lambda_bbox_giou,
    )
    gripper_loss, gripper_smooth_l1, gripper_giou = _trajectory_bbox_loss(
        name="gripper",
        pred_bbox=pred_gripper_bbox,
        target_bbox=target_gripper_bbox_traj,
        lambda_giou=lambda_bbox_giou,
    )
    total = float(lambda_object_bbox) * object_loss + float(lambda_gripper_bbox) * gripper_loss

    log_dict = {
        "loss_object_v2": total.detach(),
        "loss_object_v2_object_bbox": object_loss.detach(),
        "loss_object_v2_object_bbox_smooth_l1": object_smooth_l1.detach(),
        "loss_object_v2_object_bbox_giou": object_giou.detach(),
        "loss_object_v2_gripper_bbox": gripper_loss.detach(),
        "loss_object_v2_gripper_bbox_smooth_l1": gripper_smooth_l1.detach(),
        "loss_object_v2_gripper_bbox_giou": gripper_giou.detach(),
    }
    if target_dino_tokens is not None and float(lambda_dino) > 0.0:
        pred_dino_tokens = object_outputs["dino_tokens"]
        _require_dino_shape("pred_v2_dino_tokens", pred_dino_tokens)
        _require_dino_shape("target_v2_dino_tokens", target_dino_tokens)
        if pred_dino_tokens.shape != target_dino_tokens.shape:
            raise ValueError(
                "V2 DINO token shape mismatch: "
                f"pred={tuple(pred_dino_tokens.shape)} target={tuple(target_dino_tokens.shape)}"
            )
        target_dino_tokens = target_dino_tokens.to(device=pred_dino_tokens.device, dtype=pred_dino_tokens.dtype)
        dino_l1 = F.l1_loss(pred_dino_tokens.float(), target_dino_tokens.float())
        weighted_dino = float(lambda_dino) * dino_l1
        total = total + weighted_dino
        log_dict["loss_object_v2"] = total.detach()
        log_dict["loss_object_v2_dino"] = dino_l1.detach()
        log_dict["loss_object_v2_dino_weighted"] = weighted_dino.detach()
    return total, log_dict
