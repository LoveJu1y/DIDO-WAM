from bisect import bisect_right
from typing import Iterator, Mapping, Sequence, Sized

import torch
from torch.utils.data import Sampler


class ResumableEpochSampler(Sampler[int]):
    def __init__(self, dataset: Sized, seed: int, batch_size: int, num_processes: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.epoch = 0
        self.epoch_offset = 0
        self.resume_batch_offset = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def set_epoch_offset(self, epoch_offset: int):
        self.epoch_offset = int(epoch_offset)

    def set_resume_batch_offset(self, batch_in_epoch: int):
        self.resume_batch_offset = int(batch_in_epoch)

    def clear_resume_batch_offset(self):
        self.resume_batch_offset = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + self.epoch + self.epoch_offset)
        indices = torch.randperm(len(self.dataset), generator=g).tolist()
        if self.epoch == 0 and self.resume_batch_offset > 0:
            sample_offset = self.resume_batch_offset * self.batch_size * self.num_processes
            indices = indices[sample_offset:]
        return iter(indices)

    def __len__(self) -> int:
        return len(self.dataset)


class ResumableTaskBalancedSampler(Sampler[int]):
    """Sample frame indices with an exact hard/other mix per global batch."""

    def __init__(
        self,
        task_frame_ranges: Mapping[str, Sequence[tuple[int, int]]],
        hard_task_names: Sequence[str],
        *,
        hard_fraction: float,
        seed: int,
        batch_size: int,
        num_processes: int,
        virtual_length: int,
    ):
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.global_batch_size = self.batch_size * self.num_processes
        self.hard_fraction = float(hard_fraction)
        if not 0.0 < self.hard_fraction < 1.0:
            raise ValueError(f"hard_fraction must be in (0, 1), got {hard_fraction}")
        if self.batch_size <= 0 or self.batch_size % 2 != 0 or self.num_processes <= 0:
            raise ValueError(
                "50/50 task-balanced sampling requires a positive even per-rank batch size; "
                f"got batch_size={batch_size}, num_processes={num_processes}"
            )
        self.hard_count = round(self.global_batch_size * self.hard_fraction)
        if self.hard_count * 2 != self.global_batch_size:
            raise ValueError(
                "This sampler currently requires an exact 50/50 group split; "
                f"global_batch_size={self.global_batch_size}, hard_fraction={hard_fraction}"
            )
        self.hard_task_names = tuple(str(name) for name in hard_task_names)
        self._task_names = tuple(str(name) for name in task_frame_ranges)
        missing_hard_tasks = sorted(set(self.hard_task_names) - set(self._task_names))
        if missing_hard_tasks:
            raise ValueError(f"Hard tasks are missing from the dataset pools: {missing_hard_tasks}")
        self._hard_tasks = tuple(name for name in self.hard_task_names if name in task_frame_ranges)
        self._other_tasks = tuple(name for name in self._task_names if name not in self._hard_tasks)
        if not self._hard_tasks or not self._other_tasks:
            raise ValueError(
                "task-balanced sampling needs non-empty hard and other groups; "
                f"hard={self._hard_tasks}, other={self._other_tasks}"
            )

        self._task_ranges: dict[str, tuple[tuple[int, int], ...]] = {}
        self._task_cumulative_lengths: dict[str, tuple[int, ...]] = {}
        for task_name, ranges in task_frame_ranges.items():
            normalized = []
            cumulative = []
            total = 0
            for start, end in ranges:
                start, end = int(start), int(end)
                if start < 0 or end <= start:
                    raise ValueError(f"Invalid frame range for {task_name}: {(start, end)}")
                normalized.append((start, end))
                total += end - start
                cumulative.append(total)
            if not normalized:
                raise ValueError(f"Task {task_name!r} has no frame ranges")
            self._task_ranges[str(task_name)] = tuple(normalized)
            self._task_cumulative_lengths[str(task_name)] = tuple(cumulative)

        self.virtual_length = int(virtual_length)
        if self.virtual_length <= 0 or self.virtual_length % self.global_batch_size != 0:
            raise ValueError(
                "virtual_length must be a positive multiple of the global batch size; "
                f"got virtual_length={virtual_length}, global_batch_size={self.global_batch_size}"
            )
        self.epoch = 0
        self.epoch_offset = 0
        self.resume_batch_offset = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def set_epoch_offset(self, epoch_offset: int):
        self.epoch_offset = int(epoch_offset)

    def set_resume_batch_offset(self, batch_in_epoch: int):
        self.resume_batch_offset = int(batch_in_epoch)

    def clear_resume_batch_offset(self):
        self.resume_batch_offset = 0

    @staticmethod
    def _sample_task_frame(task_name, ranges, cumulative_lengths, generator):
        cumulative = cumulative_lengths[task_name]
        offset = int(torch.randint(cumulative[-1], (1,), generator=generator).item())
        range_index = bisect_right(cumulative, offset)
        previous_end = 0 if range_index == 0 else cumulative[range_index - 1]
        start, _ = ranges[task_name][range_index]
        return start + offset - previous_end

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch + self.epoch_offset)
        sample_offset = self.resume_batch_offset * self.global_batch_size
        generated = 0
        for _ in range(self.virtual_length // self.global_batch_size):
            # Interleave roles so every local batch remains balanced after DDP sharding.
            for position in range(self.global_batch_size):
                task_names = self._hard_tasks if position % 2 == 0 else self._other_tasks
                task_index = int(torch.randint(len(task_names), (1,), generator=generator).item())
                frame_index = self._sample_task_frame(
                    task_names[task_index],
                    self._task_ranges,
                    self._task_cumulative_lengths,
                    generator,
                )
                if generated >= sample_offset:
                    yield frame_index
                generated += 1

    def __len__(self) -> int:
        return self.virtual_length
