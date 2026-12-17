"""Contract tests for equal-length cross-GPU task sampling.

The suite covers equal and unequal task buckets, task isolation, sibling-rank
non-overlap, ``drop_last`` behavior, and deterministic epoch shuffling.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.dataset import (
    CrossGPUTaskMixedSampler,
    TASK_TO_DIR,
    VideoAllInOneDataset,
)


def _write_clip(dir_path: Path, n_frames: int) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    img = np.full((8, 8, 3), 128, dtype=np.uint8)
    for i in range(n_frames):
        cv2.imwrite(str(dir_path / f'{i:05d}.png'), img)


def _build_root(base: Path, clips_per_task: dict[str, list[int]]) -> Path:
    """clips_per_task: task -> list of frame counts per clip; the GT dir holds every clip name."""
    split = base / 'train'
    for task, frame_counts in clips_per_task.items():
        for k, n in enumerate(frame_counts):
            video = f'{task}_{k:03d}'
            _write_clip(split / TASK_TO_DIR[task] / video, n)
            _write_clip(split / 'gt' / video, n)
    return base


def _make_ds(root: Path, task_list: list[str]) -> VideoAllInOneDataset:
    return VideoAllInOneDataset(root=str(root), split='train', task_list=task_list,
                                num_frames=5, crop_size=0)


def _local_usable(ds: VideoAllInOneDataset, task_list: list[str],
                      rank: int, world: int, bs: int) -> int:
    """Compute usable samples on one rank before cross-rank equalization."""
    t_idx = rank % len(task_list)
    siblings = [r for r in range(world) if r % len(task_list) == t_idx]
    shard_n = len(range(siblings.index(rank), len(ds.task_indices[task_list[t_idx]]),
                        len(siblings)))
    return (shard_n // bs) * bs


@pytest.fixture(scope='module')
def equal_root(tmp_path_factory) -> Path:
    return _build_root(tmp_path_factory.mktemp('equal'),
                       {'dehaze': [25, 25], 'derain': [25, 25]})


@pytest.fixture(scope='module')
def unequal_root(tmp_path_factory) -> Path:

    return _build_root(tmp_path_factory.mktemp('unequal'),
                       {'dehaze': [25], 'derain': [25, 25]})


@pytest.mark.parametrize('world,bs', [(8, 2), (8, 1), (4, 2), (2, 1)])
def test_equal_buckets_noop(equal_root: Path, world: int, bs: int) -> None:
    """Use the minimum usable count while preserving already equal ranks."""
    tasks = ['dehaze', 'derain']
    ds = _make_ds(equal_root, tasks)
    old = [_local_usable(ds, tasks, r, world, bs) for r in range(world)]
    new = [len(CrossGPUTaskMixedSampler(ds, batch_size=bs, num_replicas=world, rank=r))
           for r in range(world)]
    assert len(set(new)) == 1 and new[0] == min(old)
    if len(set(old)) == 1:
        assert new == old


@pytest.mark.parametrize('world,bs', [(8, 1), (8, 2), (4, 1)])
def test_unequal_buckets_all_ranks_equal(unequal_root: Path, world: int, bs: int) -> None:
    tasks = ['dehaze', 'derain']
    ds = _make_ds(unequal_root, tasks)
    expected = min(_local_usable(ds, tasks, r, world, bs) for r in range(world))
    yielded: dict[int, list[int]] = {}
    for r in range(world):
        s = CrossGPUTaskMixedSampler(ds, batch_size=bs, num_replicas=world, rank=r)
        assert len(s) == expected
        idxs = list(s)
        assert len(idxs) == expected
        my_task = tasks[r % len(tasks)]
        assert set(idxs) <= set(ds.task_indices[my_task])
        yielded[r] = idxs
    for a in range(world):
        for b in range(a + 1, world):
            if a % len(tasks) == b % len(tasks):
                assert not (set(yielded[a]) & set(yielded[b])), f'sibling ranks {a}/{b} overlap'


def test_no_drop_last_pads_to_len(unequal_root: Path) -> None:
    ds = _make_ds(unequal_root, ['dehaze', 'derain'])
    for r in range(4):
        s = CrossGPUTaskMixedSampler(ds, batch_size=2, num_replicas=4, rank=r,
                                     drop_last=False)
        assert len(list(s)) == len(s)


def test_shuffle_determinism_and_epoch_change(unequal_root: Path) -> None:
    ds = _make_ds(unequal_root, ['dehaze', 'derain'])
    s = CrossGPUTaskMixedSampler(ds, batch_size=1, num_replicas=2, rank=1)
    s.set_epoch(3)
    a = list(s)
    s.set_epoch(3)
    assert list(s) == a
    s.set_epoch(4)
    assert list(s) != a
