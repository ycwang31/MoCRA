"""Dataset of 4K all-in-one video restoration.

Expected on-disk layout (GT shared by all four tasks):

    dataset_root/
      train/                       (case-insensitive)
        gt/                        shared ground truth
          C001_1/ 00000.JPG, 00001.JPG, ...
          C001_2/ ...
        hazy/                      input for dehaze
          C001_1/ 00000.JPG, ...
        rainy/                     input for derain
          C001_1/ ...
        noisy/                     input for denoise
          C001_1/ ...
        lowlight/                  input for lowlight
          C001_1/ ...
        flow/                      optional, precomputed flow for temporal metrics
      test/  (same structure)
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from models import aspect_size


TASK_TO_DIR: dict[str, str] = {
    'dehaze':   'hazy',
    'derain':   'rainy',
    'denoise':  'noisy',
    'lowlight': 'lowlight',
}
ALL_TASKS: tuple[str, ...] = ('dehaze', 'derain', 'denoise', 'lowlight')


def _resolve_split_dir(root: Path, split: str) -> Path:
    """Resolve the split directory with case-insensitive matching."""
    for name in (split, split.capitalize(), split.lower(), split.upper()):
        candidate = root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f'Split "{split}" not found under {root}. '
        'Please configure train_split / val_split / test_split explicitly.'
    )


class VideoAllInOneDataset(Dataset):
    """Multi-task 4K video restoration dataset.

    Each sample is a window of degraded frames with the clean center frame.
    The four tasks share one ``gt/`` directory: the same 25 clean frames per
    clip are the ground truth for haze, rain, noise and lowlight restoration.

    Training samples also carry the coarse view of the whole window
    (``coarse_frames``) and its ground truth (``coarse_gt``), together with the
    native crop windows ``crop_box`` = (top, left, size, full_h, full_w).

    Args:
        root: dataset root directory.
        split: 'train' / 'val' / 'test' (resolved case-insensitively).
        task_list: subset of ('dehaze', 'derain', 'denoise', 'lowlight').
        num_frames: window length (odd).
        crop_size: size of the random native crop during training; 0 disables cropping.
        coarse_short_side: short side of the coarse view
            (must equal ``model.bb_short_side``).
    """

    def __init__(
        self,
        root: str,
        split: str = 'train',
        task_list: list[str] | None = None,
        num_frames: int = 5,
        crop_size: int = 256,
        coarse_short_side: int = 512,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.task_list: list[str] = list(task_list) if task_list else list(ALL_TASKS)
        self.num_frames = num_frames
        self.crop_size = crop_size
        self.coarse_short_side = coarse_short_side
        self.is_train = split.lower() == 'train'

        unknown = [t for t in self.task_list if t not in TASK_TO_DIR]
        if unknown:
            raise ValueError(
                f'Unknown task names {unknown}. Expected one of {list(TASK_TO_DIR)}.'
            )
        if num_frames % 2 == 0:
            raise ValueError(f'num_frames must be odd, got {num_frames}.')

        self.split_dir = _resolve_split_dir(self.root, split)
        self.gt_root = self.split_dir / 'gt'
        if not self.gt_root.exists():
            raise FileNotFoundError(
                f'Shared GT directory not found: {self.gt_root}. '
                'Shared GT must live under each split alongside task subdirs.'
            )

        half_t = num_frames // 2
        self.samples: list[dict] = []
        self.task_indices = {t: [] for t in self.task_list}
        self._build_samples(half_t)

        if not self.samples:
            raise RuntimeError(
                f'No valid samples found under {self.split_dir} for tasks '
                f'{self.task_list}. Check on-disk layout matches the shared-GT spec.'
            )

    def _build_samples(self, half_t: int) -> None:
        for task_id, task_name in enumerate(self.task_list):
            deg_root = self.split_dir / TASK_TO_DIR[task_name]
            if not deg_root.exists():
                raise FileNotFoundError(
                    f'Degradation directory for task "{task_name}" not found: {deg_root}'
                )
            for video_dir in sorted(deg_root.iterdir()):
                if not video_dir.is_dir():
                    continue
                video_name = video_dir.name
                if not (self.gt_root / video_name).exists():
                    continue
                frames = sorted(
                    p for p in video_dir.iterdir()
                    if p.suffix.lower() in ('.png', '.jpg', '.jpeg')
                )
                n_frames = len(frames)
                if n_frames < self.num_frames:
                    continue
                ext = frames[0].suffix
                for center_idx in range(half_t, n_frames - half_t):
                    idx_in_samples = len(self.samples)
                    self.samples.append({
                        'task_name': task_name,
                        'task_id': task_id,
                        'video_name': video_name,
                        'center_idx': center_idx,
                        'n_frames': n_frames,
                        'ext': ext,
                    })
                    self.task_indices[task_name].append(idx_in_samples)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'Failed to read image: {path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / 255.0

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        task_name = s['task_name']
        video_name = s['video_name']
        center_idx = s['center_idx']
        ext = s['ext']
        half_t = self.num_frames // 2

        deg_dir = self.split_dir / TASK_TO_DIR[task_name] / video_name
        frame_paths = [deg_dir / f'{t_idx:05d}{ext}' for t_idx in range(center_idx - half_t, center_idx + half_t + 1)]
        gt_path = self.gt_root / video_name / f'{center_idx:05d}{ext}'

        degraded_frames = [self._load_image(p) for p in frame_paths]
        gt = self._load_image(gt_path)
        h, w = gt.shape[:2]

        if self.is_train and self.crop_size > 0:
            # Fixed order of random draws: horizontal flip, time reversal, top, left.
            if random.random() > 0.5:
                degraded_frames = [f[:, ::-1].copy() for f in degraded_frames]
                gt = gt[:, ::-1].copy()
            if random.random() > 0.5:
                degraded_frames = degraded_frames[::-1]

            gh, gw = aspect_size(h, w, self.coarse_short_side)
            deg_full = torch.stack([
                torch.from_numpy(f).permute(2, 0, 1) for f in degraded_frames
            ])
            coarse_frames = F.interpolate(
                deg_full, size=(gh, gw), mode='bilinear',
                align_corners=False, antialias=True,
            )
            gt_full = torch.from_numpy(gt).permute(2, 0, 1)
            coarse_gt = F.interpolate(
                gt_full.unsqueeze(0), size=(gh, gw), mode='bilinear',
                align_corners=False, antialias=True,
            ).squeeze(0)

            cs = min(self.crop_size, h, w)
            top = random.randint(0, max(0, h - cs)) & ~1
            left = random.randint(0, max(0, w - cs)) & ~1
            deg_crop = deg_full[:, :, top:top + cs, left:left + cs]
            gt_crop = gt_full[:, top:top + cs, left:left + cs]

            return {
                'degraded_frames': deg_crop.contiguous(),
                'gt': gt_crop.contiguous(),
                'coarse_frames': coarse_frames,
                'coarse_gt': coarse_gt,
                'crop_box': torch.tensor([top, left, cs, h, w], dtype=torch.long),
                'video_name': video_name,
                'frame_idx': center_idx,
            }

        return {
            'degraded_frames': torch.stack([
                torch.from_numpy(f.copy()).permute(2, 0, 1) for f in degraded_frames
            ]),
            'gt': torch.from_numpy(gt.copy()).permute(2, 0, 1),
            'task_name': task_name,
            'video_name': video_name,
            'frame_idx': center_idx,
        }


class TaskBalancedSampler(Sampler[int]):
    """Round-robin per-batch single-task sampler.

    Every contiguous block of ``batch_size`` indices holds one task, and
    consecutive blocks rotate through ``task_list`` in order. With K tasks and
    ``batch_size`` samples per GPU, every K optimizer steps cover the full task
    set exactly once.

    Args:
        dataset: VideoAllInOneDataset instance.
        batch_size: per-rank batch size.
        num_replicas: DDP world size (1 for a single GPU).
        rank: DDP rank.
        shuffle: shuffle each task bucket every epoch.
        seed: seed of the reproducible shuffling.
        drop_last: drop trailing partial blocks.
    """

    def __init__(
        self,
        dataset: VideoAllInOneDataset,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if num_replicas <= 0 or rank < 0 or rank >= num_replicas:
            raise ValueError(f'Invalid DDP args: rank={rank}, world={num_replicas}')

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        self.task_list = list(dataset.task_list)
        if not self.task_list:
            raise ValueError('dataset.task_list is empty.')

        bucket_sizes = [len(dataset.task_indices[t]) for t in self.task_list]
        per_rank_min = min(bucket_sizes) // num_replicas
        if drop_last:
            self.num_cycles = (per_rank_min // batch_size) * batch_size
        else:
            self.num_cycles = math.ceil(per_rank_min / batch_size) * batch_size
        self._length = self.num_cycles * len(self.task_list)

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        per_task_indices: dict[str, list[int]] = {}
        for task in self.task_list:
            all_idx = list(self.dataset.task_indices[task])
            if self.shuffle:
                perm = torch.randperm(len(all_idx), generator=g).tolist()
                all_idx = [all_idx[i] for i in perm]
            shard = all_idx[self.rank::self.num_replicas]
            shard = shard[: self.num_cycles]
            per_task_indices[task] = shard

        cursor = {t: 0 for t in self.task_list}
        out: list[int] = []
        while True:
            exhausted = False
            for task in self.task_list:
                start = cursor[task]
                end = start + self.batch_size
                if end > len(per_task_indices[task]):
                    exhausted = True
                    break
                out.extend(per_task_indices[task][start:end])
                cursor[task] = end
            if exhausted:
                break
        yield from out


class CrossGPUTaskMixedSampler(Sampler[int]):
    """Per-rank single-task sampler that places different tasks on different ranks.

    With ``world_size >= num_tasks``, ranks are partitioned by
    ``rank % num_tasks``, so every DDP optimizer step sees all tasks at once in
    the gradient all-reduce. The per-rank memory cost equals the single-task
    case (one task x ``batch_size`` samples). With ``world_size=8`` and
    ``num_tasks=4``, two ranks cover each task. Per-rank epoch lengths are
    equalized to the global minimum so that DDP collectives stay in lockstep
    when task buckets differ in size.

    Raises when ``world_size < num_tasks``; use ``TaskBalancedSampler`` with
    gradient accumulation instead.

    Args:
        dataset: VideoAllInOneDataset instance.
        batch_size: per-rank batch size.
        num_replicas: DDP world size.
        rank: DDP rank.
        shuffle: shuffle the per-task bucket every epoch.
        seed: seed of the reproducible shuffling.
        drop_last: drop trailing partial blocks.
    """

    def __init__(
        self,
        dataset: VideoAllInOneDataset,
        batch_size: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if num_replicas <= 0 or rank < 0 or rank >= num_replicas:
            raise ValueError(f'Invalid DDP args: rank={rank}, world={num_replicas}')
        task_list = list(dataset.task_list)
        if not task_list:
            raise ValueError('dataset.task_list is empty.')
        if num_replicas < len(task_list):
            raise ValueError(
                f'CrossGPUTaskMixedSampler requires world_size >= num_tasks '
                f'(got world_size={num_replicas}, num_tasks={len(task_list)}). '
                'Use TaskBalancedSampler + gradient_accumulation_steps as fallback.'
            )

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.task_list = task_list
        self.epoch = 0

        self.my_task_idx = rank % len(task_list)
        self.my_task = task_list[self.my_task_idx]

        sibling_ranks = [r for r in range(num_replicas) if r % len(task_list) == self.my_task_idx]
        self._num_siblings = len(sibling_ranks)
        self._local_pos = sibling_ranks.index(rank)

        def _usable(shard_n: int) -> int:
            if drop_last:
                return (shard_n // batch_size) * batch_size
            return math.ceil(shard_n / batch_size) * batch_size

        per_rank_usable = []
        for r in range(num_replicas):
            t_idx = r % len(task_list)
            sibling_ranks_r = [x for x in range(num_replicas) if x % len(task_list) == t_idx]
            pos = sibling_ranks_r.index(r)
            bucket_n = len(dataset.task_indices[task_list[t_idx]])
            per_rank_usable.append(_usable(len(range(pos, bucket_n, len(sibling_ranks_r)))))
        self._length = min(per_rank_usable)

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch + 100_003 * self.my_task_idx)

        bucket = list(self.dataset.task_indices[self.my_task])
        if self.shuffle:
            perm = torch.randperm(len(bucket), generator=g).tolist()
            bucket = [bucket[i] for i in perm]

        sharded = bucket[self._local_pos::self._num_siblings][: self._length]
        if not self.drop_last:
            while len(sharded) < self._length:
                sharded.append(sharded[len(sharded) % max(len(bucket), 1)])
        yield from sharded


def build_train_sampler(
    dataset: VideoAllInOneDataset,
    strategy: str,
    batch_size: int,
    num_replicas: int,
    rank: int,
    seed: int = 42,
) -> tuple[Sampler[int] | None, str]:
    """Select the training sampler; returns (sampler, resolved_strategy).

    When ``strategy='cross_gpu_task_mixed'`` but ``world_size < num_tasks``,
    falls back to ``task_balanced``; enable ``gradient_accumulation_steps`` to
    compensate.
    """
    num_tasks = len(dataset.task_list)
    if strategy == 'cross_gpu_task_mixed' and num_replicas >= num_tasks:
        return (
            CrossGPUTaskMixedSampler(
                dataset, batch_size=batch_size, num_replicas=num_replicas,
                rank=rank, shuffle=True, seed=seed, drop_last=True,
            ),
            'cross_gpu_task_mixed',
        )
    if strategy == 'cross_gpu_task_mixed':
        return (
            TaskBalancedSampler(
                dataset, batch_size=batch_size, num_replicas=num_replicas,
                rank=rank, shuffle=True, seed=seed, drop_last=True,
            ),
            'task_balanced_fallback',
        )
    if strategy == 'task_balanced':
        return (
            TaskBalancedSampler(
                dataset, batch_size=batch_size, num_replicas=num_replicas,
                rank=rank, shuffle=True, seed=seed, drop_last=True,
            ),
            'task_balanced',
        )
    raise ValueError(f'Unknown sampling_strategy: {strategy}')


__all__ = [
    'VideoAllInOneDataset',
    'TaskBalancedSampler',
    'CrossGPUTaskMixedSampler',
    'build_train_sampler',
    'TASK_TO_DIR',
    'ALL_TASKS',
]
