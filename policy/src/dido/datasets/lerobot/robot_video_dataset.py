import hashlib
import json
import os
import re
from typing import Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from dido.prompt_styles import SUPPORTED_PROMPT_STYLES, canonical_prompt_style
from dido.utils.logging_config import get_logger
from dido.utils import misc, pytorch_utils
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
TURBO_INSTRUCTION_PROMPT = "{task}"
DIDO_PROGRESS_INSTRUCTION_PROMPT = (
    "A video recorded from a robot's point of view. Based on the first frame, "
    "infer the current task progress and complete the full instruction: {task}"
)


def _dataset_init_debug(message: str) -> None:
    debug = os.environ.get("DIDO_DATASET_INIT_DEBUG", os.environ.get("FASTWAM_DATASET_INIT_DEBUG", "0"))
    if debug.lower() in {"1", "true", "yes", "on"}:
        print(f"[RobotVideoDataset:init] {message}", flush=True)


def _is_main_process() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    rank = os.environ.get("RANK")
    return rank is None or int(rank) == 0


def format_task_prompt(task: str, prompt_style: str = "dido_template") -> str:
    task = str(task).strip()
    prompt_style = canonical_prompt_style(prompt_style)
    if prompt_style == "dido_template":
        return DEFAULT_PROMPT.format(task=task)
    if prompt_style == "turbo_instruction":
        return TURBO_INSTRUCTION_PROMPT.format(task=task)
    return DIDO_PROGRESS_INSTRUCTION_PROMPT.format(task=task)


def _to_python_scalar(value):
    if hasattr(value, "numel") and value.numel() == 1:
        return value.item()
    if hasattr(value, "item"):
        return value.item()
    return value


_EPISODE_INDEX_RE = re.compile(rb'"episode_index"\s*:\s*(\d+)')


def _offset_cache_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.fastwam_offsets.json")


def _load_episode_bbox_offset_index(path: Path) -> dict[int, int]:
    stat = path.stat()
    cache_path = _offset_cache_path(path)
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text())
            if (
                int(payload.get("size", -1)) == stat.st_size
                and int(payload.get("mtime_ns", -1)) == stat.st_mtime_ns
            ):
                return {int(k): int(v) for k, v in payload["offsets"].items()}
        except Exception:
            pass

    offsets: dict[int, int] = {}
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            match = _EPISODE_INDEX_RE.search(line[:256])
            if match is None:
                record = json.loads(line)
                episode_index = int(record["episode_index"])
            else:
                episode_index = int(match.group(1))
            offsets[episode_index] = offset

    payload = {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "offsets": {str(k): int(v) for k, v in offsets.items()},
    }
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp_path, cache_path)
    return offsets


def _load_jsonl_record_at(path: Path, offset: int) -> dict:
    with path.open("rb") as handle:
        handle.seek(offset)
        return json.loads(handle.readline())


class LazyObjectGripperAnnotations:
    def __init__(self, records: dict[tuple[str, int], dict[str, tuple[Path, int]]]):
        self.records = records

    def __contains__(self, key: tuple[str, int]) -> bool:
        return key in self.records

    def __getitem__(self, key: tuple[str, int]) -> dict[str, dict]:
        record = self.records[key]
        return {
            name: _load_jsonl_record_at(path, offset)
            for name, (path, offset) in record.items()
        }


def _dense_bbox_track(record: dict, key: str) -> list:
    dense = record.get("dense_labels", {})
    if isinstance(dense, dict):
        boxes = dense.get(key)
        if isinstance(boxes, list):
            return boxes
        boxes = dense.get("active_bbox")
        if isinstance(boxes, list):
            return boxes
    raise ValueError(f"Missing dense bbox track `{key}` for episode {record.get('episode_index')}")


def _xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    return torch.stack((0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1), dim=-1)


def _source_xyxy_to_final_left_half(boxes: torch.Tensor) -> torch.Tensor:
    final = boxes.clone()
    final[:, 0] = final[:, 0] * 0.5
    final[:, 2] = final[:, 2] * 0.5
    return final


def _source_xyxy_to_final_robotwin_top_384x320(boxes: torch.Tensor) -> torch.Tensor:
    final = boxes.clone()
    top_panel_scale = 256.0 / 384.0
    final[:, 1] = final[:, 1] * top_panel_scale
    final[:, 3] = final[:, 3] * top_panel_scale
    return final


def _source_xyxy_to_final(boxes: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "libero_left_half":
        return _source_xyxy_to_final_left_half(boxes)
    if layout == "robotwin_top_384x320":
        return _source_xyxy_to_final_robotwin_top_384x320(boxes)
    raise ValueError(
        f"Unsupported object bbox layout: {layout!r}. "
        "Expected one of: 'libero_left_half', 'robotwin_top_384x320'."
    )


def _load_object_gripper_annotations(annotation_root: Path) -> LazyObjectGripperAnnotations:
    result = {}
    object_file = "episode_sam3_bboxes_from_dino_final.jsonl"
    gripper_file = "episode_gripper_state_bboxes_final.jsonl"
    for dataset_dir in sorted(path for path in annotation_root.iterdir() if path.is_dir()):
        annotation_dir = dataset_dir / "annotations"
        object_path = annotation_dir / object_file
        gripper_path = annotation_dir / gripper_file
        if not object_path.exists() or not gripper_path.exists():
            continue
        object_index = _load_episode_bbox_offset_index(object_path)
        gripper_index = _load_episode_bbox_offset_index(gripper_path)
        for episode_index in sorted(set(object_index) & set(gripper_index)):
            result[(dataset_dir.name, episode_index)] = {
                "object": (object_path, object_index[episode_index]),
                "gripper": (gripper_path, gripper_index[episode_index]),
            }
    if not result:
        raise FileNotFoundError(f"No object/gripper annotation pairs found under {annotation_root}")
    return LazyObjectGripperAnnotations(result)

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        prompt_style: str = "dido_template",
        return_sample_metadata: bool = False,
        object_gripper_annotation_root: Optional[str] = None,
        object_bbox_layout: str = "libero_left_half",
        return_object_gripper_bbox_traj: bool = False,
        require_object_gripper_bbox_traj: bool = False,
        episode_indices_path: Optional[str] = None,
    ):
        _dataset_init_debug("start BaseLerobotDataset")
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            episode_indices_path=episode_indices_path,
        )
        _dataset_init_debug(f"BaseLerobotDataset ready len={len(self.lerobot_dataset)}")
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.prompt_style = canonical_prompt_style(str(prompt_style))
        self.return_sample_metadata = bool(return_sample_metadata)
        self.return_object_gripper_bbox_traj = bool(return_object_gripper_bbox_traj)
        self.require_object_gripper_bbox_traj = bool(require_object_gripper_bbox_traj)
        if self.return_object_gripper_bbox_traj and not object_gripper_annotation_root:
            raise ValueError(
                "`object_gripper_annotation_root` is required when "
                "`return_object_gripper_bbox_traj=true`."
            )
        self.object_gripper_annotation_root = (
            Path(object_gripper_annotation_root) if object_gripper_annotation_root else None
        )
        self.object_bbox_layout = str(object_bbox_layout)
        if self.object_bbox_layout not in {"libero_left_half", "robotwin_top_384x320"}:
            raise ValueError(
                f"Unsupported object_bbox_layout={self.object_bbox_layout!r}; "
                "expected 'libero_left_half' or 'robotwin_top_384x320'."
            )
        if self.return_object_gripper_bbox_traj:
            _dataset_init_debug("load object/gripper annotation offsets")
            self.object_gripper_annotations = _load_object_gripper_annotations(
                self.object_gripper_annotation_root
            )
            _dataset_init_debug("object/gripper annotation offsets ready")
        else:
            self.object_gripper_annotations = None

        _dataset_init_debug("build image transforms")
        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            _dataset_init_debug("instantiate processor")
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            _dataset_init_debug("processor ready")
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if _is_main_process():
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                _dataset_init_debug(f"load dataset stats {pretrained_norm_stats}")
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                _dataset_init_debug("dataset stats loaded")
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                _dataset_init_debug("dataset stats log emitted")
                if _is_main_process():
                    _dataset_init_debug("resolve work dir for dataset stats copy")
                    work_dir = misc.get_work_dir()
                    _dataset_init_debug(f"save dataset stats copy to {work_dir}")
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                    _dataset_init_debug("dataset stats copy saved")

            _dataset_init_debug("set processor normalizer")
            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)
        _dataset_init_debug("done")
        
    def __len__(self):
        return len(self.lerobot_dataset)

    def build_task_frame_pools(self, task_group_names_path: str) -> dict[str, list[tuple[int, int]]]:
        return self.lerobot_dataset.build_task_frame_pools(task_group_names_path)

    def _dataset_name_for_sample(self, sample) -> str:
        dataset_index = int(_to_python_scalar(sample["dataset_index"]))
        return Path(self.lerobot_dataset.multi_dataset._datasets[dataset_index].root).name

    def _sample_metadata(self, sample, frame_indices: list[int]) -> dict:
        metadata = {
            "sample_idx": torch.tensor(int(_to_python_scalar(sample["idx"])), dtype=torch.long),
            "dataset_index": torch.tensor(int(_to_python_scalar(sample["dataset_index"])), dtype=torch.long),
            "episode_index": torch.tensor(int(_to_python_scalar(sample["episode_index"])), dtype=torch.long),
            "frame_index": torch.tensor(int(_to_python_scalar(sample["frame_index"])), dtype=torch.long),
            "timestamp": torch.tensor(float(_to_python_scalar(sample["timestamp"])), dtype=torch.float32),
            "task_index": torch.tensor(int(_to_python_scalar(sample["task_index"])), dtype=torch.long),
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
            "dataset_name": self._dataset_name_for_sample(sample),
        }
        return metadata

    def _object_gripper_bbox_targets(self, sample, frame_indices: list[int]) -> dict[str, torch.Tensor]:
        if self.object_gripper_annotations is None:
            raise RuntimeError("object/gripper annotations are not loaded")
        dataset_name = self._dataset_name_for_sample(sample)
        episode_index = int(_to_python_scalar(sample["episode_index"]))
        key = (dataset_name, episode_index)
        if key not in self.object_gripper_annotations:
            raise KeyError(f"Missing object/gripper annotations for {key}")

        records = self.object_gripper_annotations[key]
        object_track = _dense_bbox_track(records["object"], "active_bbox")
        gripper_track = _dense_bbox_track(records["gripper"], "gripper_bbox")

        object_boxes = []
        gripper_boxes = []
        bbox_is_pad = []
        for frame_index in frame_indices:
            object_index = min(frame_index, len(object_track) - 1)
            gripper_index = min(frame_index, len(gripper_track) - 1)
            bbox_is_pad.append(
                frame_index >= len(object_track) or frame_index >= len(gripper_track)
            )
            object_boxes.append([float(value) for value in object_track[object_index]])
            gripper_boxes.append([float(value) for value in gripper_track[gripper_index]])

        object_source = torch.tensor(object_boxes, dtype=torch.float32)
        gripper_source = torch.tensor(gripper_boxes, dtype=torch.float32)
        object_final = _source_xyxy_to_final(object_source, self.object_bbox_layout)
        gripper_final = _source_xyxy_to_final(gripper_source, self.object_bbox_layout)
        return {
            "object_bbox_traj": _xyxy_to_cxcywh(object_final),
            "gripper_bbox_traj": _xyxy_to_cxcywh(gripper_final),
            "object_bbox_xyxy_source": object_source,
            "gripper_bbox_xyxy_source": gripper_source,
            "object_bbox_xyxy_final": object_final,
            "gripper_bbox_xyxy_final": gripper_final,
            "object_gripper_bbox_is_pad": torch.tensor(bbox_is_pad, dtype=torch.bool),
        }

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        
        start_frame_index = int(_to_python_scalar(sample["frame_index"]))
        frame_indices = [
            start_frame_index + i * self.lerobot_dataset.global_sample_stride
            for i in range(self.num_frames)
        ]

        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = format_task_prompt(task, prompt_style=self.prompt_style)

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)
        
        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if self.return_sample_metadata or self.return_object_gripper_bbox_traj:
            data.update(self._sample_metadata(sample, frame_indices=frame_indices))
        if self.return_object_gripper_bbox_traj:
            try:
                data.update(self._object_gripper_bbox_targets(sample, frame_indices=frame_indices))
            except Exception:
                if self.require_object_gripper_bbox_traj:
                    raise
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            # trace back
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data
