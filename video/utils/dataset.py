from utils.lmdb import get_array_shape_from_lmdb, retrieve_row_from_lmdb
from torch.utils.data import Dataset
import numpy as np
import torch
import lmdb
import json
from PIL import Image
import os
import torchvision.transforms.functional as TF
import pandas as pd
import cv2
import random
from pathlib import Path
from video_runtime import resolve_csv_path
import decord
from torchvision.transforms.functional import resize
from torch.utils.data.distributed import DistributedSampler

class OffsetDistributedSampler(DistributedSampler):
    def __init__(self, dataset, initial_step=0, gpu_num=4, **kwargs):
        super().__init__(dataset, **kwargs)
        if initial_step < len(dataset) // gpu_num:
            self.initial_step = initial_step
        else:
            self.initial_step = (
                (initial_step * gpu_num - len(dataset)) % len(dataset)
            ) // (gpu_num * gpu_num)
        self.first_time = True  # 标志位，表示是否是第一次加载

    def __iter__(self):
        # 获取原始索引
        indices = list(super().__iter__())

        # 如果是第一次加载，跳过前 initial_step 个索引
        if self.first_time and self.initial_step > 0:
            indices = indices[self.initial_step :]
            self.first_time = False  # 标志位设为 False，后续不再跳过

        return iter(indices)


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.rstrip() for line in f]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


class TextFolderDataset(Dataset):
    def __init__(self, data_path):
        self.texts = []
        for file in os.listdir(data_path):
            if file.endswith(".txt"):
                with open(os.path.join(data_path, file), "r") as f:
                    text = f.read().strip()
                    self.texts.append(text)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"prompts": self.texts[idx], "idx": idx}


class ODERegressionLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }


class ShardingLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.envs = []
        self.index = []

        for fname in sorted(os.listdir(data_path)):
            path = os.path.join(data_path, fname)
            env = lmdb.open(path,
                            readonly=True,
                            lock=False,
                            readahead=False,
                            meminit=False)
            self.envs.append(env)

        self.latents_shape = [None] * len(self.envs)
        for shard_id, env in enumerate(self.envs):
            self.latents_shape[shard_id] = get_array_shape_from_lmdb(env, 'latents')
            for local_i in range(self.latents_shape[shard_id][0]):
                self.index.append((shard_id, local_i))

            # print("shard_id ", shard_id, " local_i ", local_i)

        self.max_pair = max_pair

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        """
            Outputs:
                - prompts: List of Strings
                - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        shard_id, local_idx = self.index[idx]

        latents = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "latents", np.float16, local_idx,
            shape=self.latents_shape[shard_id][1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "prompts", str, local_idx
        )

        img = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "img", np.uint8, local_idx,
            shape=(480, 832, 3)
        )
        img = Image.fromarray(img)
        img = TF.to_tensor(img).sub_(0.5).div_(0.5)

        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32),
            "img": img
        }


class TextImagePairDataset(Dataset):
    def __init__(
        self,
        data_dir,
        transform=None,
        eval_first_n=-1,
        pad_to_multiple_of=None
    ):
        """
        Args:
            data_dir (str): Path to the directory containing:
                - target_crop_info_*.json (metadata file)
                - */ (subdirectory containing images with matching aspect ratio)
            transform (callable, optional): Optional transform to be applied on the image
        """
        self.transform = transform
        data_dir = Path(data_dir)

        # Find the metadata JSON file
        metadata_files = list(data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {data_dir}")
        if len(metadata_files) > 1:
            raise ValueError(f"Multiple metadata files found in {data_dir}")

        metadata_path = metadata_files[0]
        # Extract aspect ratio from metadata filename (e.g. target_crop_info_26-15.json -> 26-15)
        aspect_ratio = metadata_path.stem.split('_')[-1]

        # Use aspect ratio subfolder for images
        self.image_dir = data_dir / aspect_ratio
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        eval_first_n = eval_first_n if eval_first_n != -1 else len(self.metadata)
        self.metadata = self.metadata[:eval_first_n]

        # Verify all images exist
        for item in self.metadata:
            image_path = self.image_dir / item['file_name']
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        self.dummy_prompt = "DUMMY PROMPT"
        self.pre_pad_len = len(self.metadata)
        if pad_to_multiple_of is not None and len(self.metadata) % pad_to_multiple_of != 0:
            # Duplicate the last entry
            self.metadata += [self.metadata[-1]] * (
                pad_to_multiple_of - len(self.metadata) % pad_to_multiple_of
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Returns:
            dict: A dictionary containing:
                - image: PIL Image
                - caption: str
                - target_bbox: list of int [x1, y1, x2, y2]
                - target_ratio: str
                - type: str
                - origin_size: tuple of int (width, height)
        """
        item = self.metadata[idx]

        # Load image
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')

        # Apply transform if specified
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'prompts': item['caption'],
            'target_bbox': item['target_crop']['target_bbox'],
            'target_ratio': item['target_crop']['target_ratio'],
            'type': item['type'],
            'origin_size': (item['origin_width'], item['origin_height']),
            'idx': idx
        }


class ODERegressionCSVDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        max_pair: int = int(1e8),
        num_frames=81,
        h=480,
        w=832,
        object_aware: bool = False,
        object_aware_version: str = "v1_frame0_cache",
        object_gripper_annotation_root: str | None = None,
        object_dino_cache_root: str | None = None,
        object_bbox_layout: str = "libero_left_half",
    ):
        self.max_pair = max_pair
        self.data = pd.read_csv(data_path)
        self.csv_path = str(Path(data_path).expanduser().resolve())
        self.data["text"] = self.data["text"].fillna("")
        self.log_file = "log/datasets_error_log.txt"
        self.num_frames = num_frames
        self.h = h
        self.w = w
        self.object_aware = object_aware
        self.object_aware_version = object_aware_version
        self.object_gripper_annotation_root = object_gripper_annotation_root
        self.object_dino_cache_root = Path(object_dino_cache_root) if object_dino_cache_root else None
        self.object_bbox_layout = str(object_bbox_layout)
        self.object_dino_cache = None
        self.object_dino_cache_metadata = None
        self.object_gripper_annotations = None
        if self.object_aware and self.object_aware_version == "v2_densebbox":
            if not object_gripper_annotation_root:
                raise ValueError("object_aware_version='v2_densebbox' requires object_gripper_annotation_root")
            required_annotation_keys = self._required_annotation_keys()
            self.object_gripper_annotations = self._load_object_gripper_annotations(
                Path(object_gripper_annotation_root),
                required_keys=required_annotation_keys,
            )
            if self.object_dino_cache_root is not None:
                from video_cache import check_cache_assets

                check_cache_assets(
                    self.csv_path, self.object_dino_cache_root,
                    expected_layout=self.object_bbox_layout,
                )
                self.object_dino_cache, self.object_dino_cache_metadata = self._load_packed_dino_cache(
                    self.object_dino_cache_root
                )
                if self.object_dino_cache.shape[0] != len(self.data):
                    raise ValueError(
                        "object_dino_cache row count must match CSV row count: "
                        f"cache={self.object_dino_cache.shape[0]} csv={len(self.data)}"
                    )

    def __len__(self):
        return len(self.data)

    def _get_video_path(self, sample) -> str:
        path = sample.get("path")
        if isinstance(path, str) and path:
            return resolve_csv_path(path, self.csv_path)

        path = sample.get("video_path")
        if isinstance(path, str) and path:
            return resolve_csv_path(path, self.csv_path)

        raise ValueError("Error: missing `path`/`video_path` in dataset row")

    def _preprocess_video(self, sample) -> torch.Tensor:
        path = self._get_video_path(sample)
        num_frames = sample["num_frames"]
        if num_frames < self.num_frames:
            raise ValueError(f"Error: num_frames < {self.num_frames}")
        frame_indices = list(range(self.num_frames))

        if path.endswith(".mp4") or path.endswith(".mkv"):
            path = Path(path)
            video_reader = decord.VideoReader(uri=path.as_posix())
            frames = torch.tensor(
                video_reader.get_batch(frame_indices).asnumpy()
            ).float()  # [T, H, W, C]
            frames = frames.permute(0, 3, 1, 2).contiguous()  # [T, C, H, W]
        else:
            image_files = sorted(os.listdir(path))
            if not os.path.isdir(path) or not image_files:
                raise ValueError("Error: Invalid images path or no images found")
            frames = []
            for frame_index in frame_indices:
                frame_path = os.path.join(path, image_files[frame_index])
                frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            frames = np.stack(frames)
            frames = torch.from_numpy(frames).float()
            frames = frames.permute(0, 3, 1, 2).contiguous()  # [T, C, H, W]

        video_tensor = torch.stack([resize(frame, (self.h, self.w)) for frame in frames], dim=0)
        video_tensor = video_tensor.permute(1, 0, 2, 3) / 255.0
        video_tensor = video_tensor * 2 - 1
        return video_tensor

    def _preprocess_roi_mask(self, sample) -> torch.Tensor | None:
        mask_path = sample.get("mask_path")
        if not isinstance(mask_path, str) or not mask_path:
            return None

        roi_mask = np.load(resolve_csv_path(mask_path, self.csv_path))
        if roi_mask.ndim != 3:
            raise ValueError(f"Error: roi_mask must have shape [T, H, W], got {roi_mask.shape}")
        if roi_mask.shape[0] < self.num_frames:
            raise ValueError(f"Error: roi_mask frames < {self.num_frames}")

        roi_mask = torch.from_numpy(roi_mask[:self.num_frames]).float().unsqueeze(1)
        roi_mask = resize(roi_mask, (self.h, self.w), interpolation=TF.InterpolationMode.NEAREST)
        roi_mask = roi_mask.squeeze(1)
        return roi_mask

    def _preprocess_object_cache(self, sample) -> dict[str, torch.Tensor]:
        object_cache_valid = sample.get("object_cache_valid")
        if str(object_cache_valid) not in ("1", "1.0", "True", "true"):
            raise ValueError(f"Error: invalid object cache row, object_cache_valid={object_cache_valid}")

        dino_path = sample.get("frame0_dino_path")
        if not isinstance(dino_path, str) or not dino_path:
            raise ValueError("Error: missing frame0_dino_path in object-aware row")
        dino_path = resolve_csv_path(dino_path, self.csv_path)
        if not os.path.exists(dino_path):
            raise FileNotFoundError(f"Error: frame0_dino_path not found: {dino_path}")

        cache = torch.load(dino_path, map_location="cpu")
        object_bbox = cache.get("frame0_bbox_cxcywh_norm")
        object_dino_tokens = cache.get("dino_tokens")
        if not isinstance(object_bbox, torch.Tensor):
            raise ValueError(f"Error: frame0_bbox_cxcywh_norm missing or not tensor in {dino_path}")
        if not isinstance(object_dino_tokens, torch.Tensor):
            raise ValueError(f"Error: dino_tokens missing or not tensor in {dino_path}")

        object_bbox = object_bbox.float()
        object_dino_tokens = object_dino_tokens.float()
        if tuple(object_bbox.shape) != (4,):
            raise ValueError(f"Error: object_bbox must have shape [4], got {tuple(object_bbox.shape)}")
        if tuple(object_dino_tokens.shape) != (4, 16, 768):
            raise ValueError(
                "Error: object_dino_tokens must have shape [4, 16, 768], "
                f"got {tuple(object_dino_tokens.shape)}"
            )

        return {
            "object_bbox": object_bbox,
            "object_dino_tokens": object_dino_tokens,
        }

    @staticmethod
    def _load_packed_dino_cache(cache_root: Path) -> tuple[torch.Tensor, dict]:
        metadata_path = cache_root / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing DINO cache metadata: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        tensor_name = metadata.get("tensor_file", "dinov3_tokens_float16.pt")
        tensor_path = cache_root / tensor_name
        if not tensor_path.exists():
            raise FileNotFoundError(f"Missing DINO cache tensor: {tensor_path}")
        tokens = torch.load(tensor_path, map_location="cpu")
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"DINO cache tensor must be a torch.Tensor, got {type(tokens)!r}")
        if tokens.ndim != 4:
            raise ValueError(f"DINO cache tensor must have shape [N,L,T,D], got {tuple(tokens.shape)}")
        if tokens.shape[1] != 4:
            raise ValueError(f"DINO cache must contain 4 readout layers, got shape {tuple(tokens.shape)}")
        if int(metadata.get("hidden_size", tokens.shape[-1])) == 1024 and not bool(metadata.get("token_layernorm", False)):
            raise ValueError(
                "DINOv3 packed cache is missing token_layernorm=true. "
                "Rebuild it with scripts/robot/build_object_gripper_v2_dinov3_cache.py "
                "so raw high-scale DINOv3 hidden states are not used as targets."
            )
        return tokens.contiguous(), metadata

    def _preprocess_packed_dino_cache(self, index: int) -> dict[str, torch.Tensor]:
        if self.object_dino_cache is None:
            return {}
        if index < 0 or index >= self.object_dino_cache.shape[0]:
            raise IndexError(f"DINO cache index {index} outside cache rows {self.object_dino_cache.shape[0]}")
        return {"object_dino_tokens": self.object_dino_cache[index].float()}

    @staticmethod
    def _iter_jsonl(path: Path):
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Failed to parse {path}:{line_no}") from exc

    def _required_annotation_keys(self) -> set[tuple[str, int]] | None:
        if "dataset_name" not in self.data.columns or "episode_index" not in self.data.columns:
            return None
        keys: set[tuple[str, int]] = set()
        for dataset_name, episode_index in zip(self.data["dataset_name"], self.data["episode_index"]):
            if pd.isna(dataset_name) or pd.isna(episode_index):
                return None
            keys.add((str(dataset_name), int(episode_index)))
        return keys

    @staticmethod
    def _episode_index_from_jsonl_line(line: str) -> int | None:
        marker = '"episode_index":'
        start = line.find(marker)
        if start < 0:
            return None
        start += len(marker)
        while start < len(line) and line[start].isspace():
            start += 1
        end = start
        while end < len(line) and line[end].isdigit():
            end += 1
        if end == start:
            return None
        return int(line[start:end])

    @classmethod
    def _load_episode_index(cls, path: Path, episode_filter: set[int] | None = None) -> dict[int, dict]:
        index = {}
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                if episode_filter is not None:
                    episode_index = cls._episode_index_from_jsonl_line(line)
                    if episode_index not in episode_filter:
                        continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Failed to parse {path}:{line_no}") from exc
                episode_index = int(record["episode_index"])
                if episode_filter is not None and episode_index not in episode_filter:
                    continue
                if episode_index in index:
                    raise ValueError(f"Duplicate episode_index={episode_index} in {path}")
                index[episode_index] = record
        return index

    @classmethod
    def _load_object_gripper_annotations(
        cls,
        annotation_root: Path,
        required_keys: set[tuple[str, int]] | None = None,
    ) -> dict[tuple[str, int], dict]:
        result = {}
        object_file = "episode_sam3_bboxes_from_dino_final.jsonl"
        gripper_file = "episode_gripper_state_bboxes_final.jsonl"
        for dataset_dir in sorted(path for path in annotation_root.iterdir() if path.is_dir()):
            episode_filter = None
            if required_keys is not None:
                episode_filter = {episode for dataset, episode in required_keys if dataset == dataset_dir.name}
                if not episode_filter:
                    continue
            annotation_dir = dataset_dir / "annotations"
            object_path = annotation_dir / object_file
            gripper_path = annotation_dir / gripper_file
            if not object_path.exists() or not gripper_path.exists():
                continue
            object_index = cls._load_episode_index(object_path, episode_filter=episode_filter)
            gripper_index = cls._load_episode_index(gripper_path, episode_filter=episode_filter)
            for episode_index in sorted(set(object_index) & set(gripper_index)):
                result[(dataset_dir.name, episode_index)] = {
                    "object": object_index[episode_index],
                    "gripper": gripper_index[episode_index],
                }
        if not result:
            raise FileNotFoundError(f"No object/gripper annotation pairs found under {annotation_root}")
        return result

    @staticmethod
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

    @staticmethod
    def _parse_frame_indices(sample) -> list[int]:
        raw = sample.get("frame_indices_json")
        if isinstance(raw, str) and raw:
            frame_indices = [int(value) for value in json.loads(raw)]
        else:
            start_step = int(sample.get("start_step", 0))
            frame_stride = int(sample.get("frame_stride", 1))
            num_frames = int(sample.get("num_frames", 0))
            frame_indices = [start_step + i * frame_stride for i in range(num_frames)]
        return frame_indices

    @staticmethod
    def _xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        return torch.stack(
            (
                0.5 * (x1 + x2),
                0.5 * (y1 + y2),
                x2 - x1,
                y2 - y1,
            ),
            dim=-1,
        )

    @staticmethod
    def _source_xyxy_to_final_left_half(boxes: torch.Tensor) -> torch.Tensor:
        final = boxes.clone()
        final[:, 0] = final[:, 0] * 0.5
        final[:, 2] = final[:, 2] * 0.5
        return final

    @staticmethod
    def _source_xyxy_to_final_robotwin_top_384x320(boxes: torch.Tensor) -> torch.Tensor:
        final = boxes.clone()
        final[:, 1] = final[:, 1] * (256.0 / 384.0)
        final[:, 3] = final[:, 3] * (256.0 / 384.0)
        return final

    def _source_xyxy_to_final(self, boxes: torch.Tensor) -> torch.Tensor:
        if self.object_bbox_layout == "libero_left_half":
            return self._source_xyxy_to_final_left_half(boxes)
        if self.object_bbox_layout == "robotwin_top_384x320":
            return self._source_xyxy_to_final_robotwin_top_384x320(boxes)
        raise ValueError(
            "`object_bbox_layout` must be one of "
            "('libero_left_half', 'robotwin_top_384x320'), "
            f"got {self.object_bbox_layout!r}"
        )

    def _preprocess_object_gripper_v2(self, sample) -> dict[str, torch.Tensor]:
        if self.object_gripper_annotations is None:
            raise RuntimeError("object_gripper_annotations were not loaded")
        dataset_name = str(sample.get("dataset_name"))
        episode_index = int(sample.get("episode_index"))
        key = (dataset_name, episode_index)
        if key not in self.object_gripper_annotations:
            raise KeyError(f"Missing object/gripper annotations for {key}")

        frame_indices = self._parse_frame_indices(sample)
        if len(frame_indices) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} frame indices, got {len(frame_indices)}")

        records = self.object_gripper_annotations[key]
        object_track = self._dense_bbox_track(records["object"], "active_bbox")
        gripper_track = self._dense_bbox_track(records["gripper"], "gripper_bbox")

        object_boxes = []
        gripper_boxes = []
        for frame_index in frame_indices:
            if frame_index >= len(object_track) or frame_index >= len(gripper_track):
                raise IndexError(
                    f"frame_index={frame_index} outside annotation tracks for {key}: "
                    f"object={len(object_track)}, gripper={len(gripper_track)}"
                )
            object_boxes.append([float(value) for value in object_track[frame_index]])
            gripper_boxes.append([float(value) for value in gripper_track[frame_index]])

        object_source = torch.tensor(object_boxes, dtype=torch.float32)
        gripper_source = torch.tensor(gripper_boxes, dtype=torch.float32)
        object_final = self._source_xyxy_to_final(object_source)
        gripper_final = self._source_xyxy_to_final(gripper_source)

        return {
            "object_bbox_traj": self._xyxy_to_cxcywh(object_final),
            "gripper_bbox_traj": self._xyxy_to_cxcywh(gripper_final),
            "object_bbox_xyxy_source": object_source,
            "gripper_bbox_xyxy_source": gripper_source,
            "object_bbox_xyxy_final": object_final,
            "gripper_bbox_xyxy_final": gripper_final,
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
        }

    def __getitem__(self, index):
        sample = self.data.iloc[index]
        try:
            video = self._preprocess_video(sample)
            batch = {
                "prompts": sample["text"],
                "video": video,
                "sample_idx": int(index),
            }
            for field in ("dataset_name", "episode_index", "start_step", "path", "video_path"):
                if field in sample.index and pd.notna(sample[field]):
                    batch[field] = sample[field]
            roi_mask = self._preprocess_roi_mask(sample)
            if roi_mask is not None:
                batch["roi_mask"] = roi_mask
            if self.object_aware:
                if self.object_aware_version == "v2_densebbox":
                    batch.update(self._preprocess_object_gripper_v2(sample))
                    batch.update(self._preprocess_packed_dino_cache(int(index)))
                else:
                    batch.update(self._preprocess_object_cache(sample))
            return batch
        except Exception as e:
            if self.object_aware:
                raise
            # 记录错误日志
            Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a") as f:
                f.write(f"Error at index {index}: {str(e)}\n")
            print(f"Error at index {index}: {e}. Skipping this index.")
            # 跳过当前样本，返回 None 或抛出异常
            return {
                "prompts": "",
                "video": torch.zeros((3, self.num_frames, self.h, self.w)),  # 占位符视频张量
                "sample_idx": int(index),
            }

def cycle(dl):
    while True:
        for data in dl:
            yield data

def masks_like(tensor, zero=False, generator=None, p=0.2):
    # assert isinstance(tensor, list)
    out1 = [torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor]

    out2 = [torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor]

    if zero:
        if generator is not None:
            for u, v in zip(out1, out2):
                random_num = torch.rand(
                    1, generator=generator, device=generator.device).item()
                if random_num < p:
                    u[0, :] = torch.normal(
                        mean=-3.5,
                        std=0.5,
                        size=(1,),
                        device=u.device,
                        generator=generator).expand_as(u[0, :]).exp()
                    v[0, :] = torch.zeros_like(v[0, :])
                else:
                    u[0, :] = u[0, :]
                    v[0, :] = v[0, :]
        else:
            for u, v in zip(out1, out2):
                u[0, :] = torch.zeros_like(u[0, :])
                v[0, :] = torch.zeros_like(v[0, :])

    return out1, out2
