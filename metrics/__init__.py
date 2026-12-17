"""Metric evaluator of MoCRA.

``UnifiedEvaluator`` is the single facade consumed by
``utils.evaluate_allinone_model``: it accumulates per-frame metric values over
a test loop, optionally all-reduces them across DDP ranks, and returns the
averaged scores. It covers the full-reference perceptual metric LPIPS, the
no-reference metrics MUSIQ and MANIQA, and the temporal metrics warping error
and tLPIPS.

PSNR / SSIM / FPS / latency / GPU memory are handled inside
``utils.evaluate_allinone_model``, because they either wrap the inference call
or use the skimage reference implementation.
"""

from __future__ import annotations

import gc
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist

from .efficiency_metrics import (
    measure_gpu_memory_gib,
    measure_latency_fps,
    measure_params_m,
)
from .fr_metrics import FR_METRICS, build_fr_metric, FR_METRIC_DIRECTIONS
from .nr_metrics import NR_METRICS, build_nr_metric, NR_METRIC_DIRECTIONS
from .temporal_metrics import (
    TEMPORAL_METRICS,
    TEMPORAL_METRIC_DIRECTIONS,
    TemporalEvaluator,
)


METRIC_DIRECTIONS: dict[str, str] = {
    'psnr':      '↑',
    'ssim':      '↑',
    'lpips':     '↓',
    'musiq':     '↑',
    'maniqa':    '↑',
    'warperror': '↓',
    'tlpips':    '↓',
    'params':    '=',
    'fps':       '↑',
    'gpu_mem':   '↓',
    'latency':   '↓',
}


METRIC_ORDER: list[str] = [
    'psnr', 'ssim',
    'lpips',
    'musiq', 'maniqa',
    'warperror', 'tlpips',
    'params', 'fps', 'gpu_mem', 'latency',
]


_PYIQA_ORDER: tuple[str, ...] = ('lpips', 'musiq', 'maniqa')


@dataclass
class _PyiqaRecord:
    pred_path: Path | None = None
    gt_path: Path | None = None
    pred_tensor: torch.Tensor | None = None
    gt_tensor: torch.Tensor | None = None


def _release_metric_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def _is_oom_error(error: Exception) -> bool:
    text = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or 'out of memory' in text or 'cuda oom' in text


def _load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'cv2.imread returned None for {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device, non_blocking=device.type == 'cuda')


def _record_tensor(
    record: _PyiqaRecord,
    key: str,
    device: torch.device,
) -> torch.Tensor | None:
    if key == 'pred':
        if record.pred_path is not None:
            return _load_image_tensor(record.pred_path, device)
        if record.pred_tensor is not None:
            return record.pred_tensor.to(device, non_blocking=device.type == 'cuda')
        return None
    if record.gt_path is not None:
        return _load_image_tensor(record.gt_path, device)
    if record.gt_tensor is not None:
        return record.gt_tensor.to(device, non_blocking=device.type == 'cuda')
    return None


class UnifiedEvaluator:
    """Per-frame metric accumulator.

    Owns the pyiqa metrics and the temporal pair-wise metrics:
      * full-reference perceptual: ``lpips``
      * no-reference: ``musiq``, ``maniqa``
      * temporal: ``warperror``, ``tlpips``
    """

    _OWNED_FR: frozenset[str] = frozenset(FR_METRICS)
    _OWNED_NR: frozenset[str] = frozenset(NR_METRICS)
    _OWNED_TEMPORAL: frozenset[str] = frozenset(TEMPORAL_METRICS)

    def __init__(
        self,
        metric_names,
        device: torch.device,
        flow_dir: str | Path | None = None,
    ) -> None:
        if isinstance(metric_names, (list, tuple, set, frozenset)):
            self.names = {m.lower() for m in metric_names}
        else:
            self.names = {str(metric_names).lower()}
        self.device = device

        self.fr_metric_names = self.names & self._OWNED_FR
        self.nr_metric_names = self.names & self._OWNED_NR
        self.pyiqa_records: list[_PyiqaRecord] = []
        self.failures: dict[str, str] = {}
        self._pyiqa_computed = False

        wanted_temporal = self.names & self._OWNED_TEMPORAL
        self.temporal = TemporalEvaluator(wanted_temporal, flow_dir, device)

        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)
        self.prev_pred: torch.Tensor | None = None
        self.prev_video: str | None = None

    def has_any(self) -> bool:
        return bool(self.fr_metric_names or self.nr_metric_names or self.temporal.active())

    def needs_cached_frames(self) -> bool:
        return bool(self.fr_metric_names or self.nr_metric_names)

    def handles(self, metric_name: str) -> bool:
        m = metric_name.lower()
        return m in self.fr_metric_names or m in self.nr_metric_names or self.temporal.handles(m)

    @torch.no_grad()
    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor | None = None,
        video_name: str | None = None,
        frame_idx: int | None = None,
        pred_path: str | Path | None = None,
        gt_path: str | Path | None = None,
    ) -> None:
        """Accumulate metric values for a single-frame [1, 3, H, W] batch."""
        if self.needs_cached_frames():
            self.pyiqa_records.append(
                _PyiqaRecord(
                    pred_path=Path(pred_path) if pred_path is not None else None,
                    gt_path=Path(gt_path) if gt_path is not None else None,
                    pred_tensor=None if pred_path is not None else pred.detach().cpu(),
                    gt_tensor=None if gt is None or gt_path is not None else gt.detach().cpu(),
                )
            )

        if self.temporal.active() and self.prev_pred is not None and self.prev_video == video_name:
            scores = self.temporal.compute_pair(
                prev_pred=self.prev_pred, pred=pred, gt=gt,
                video_name=video_name, frame_idx=frame_idx,
            )
            for k, v in scores.items():
                self.sums[k] += float(v)
                self.counts[k] += 1
        self.prev_pred = pred.detach()
        self.prev_video = video_name

    def _build_pyiqa_metric(self, metric_name: str, device: torch.device) -> torch.nn.Module:
        if metric_name in self._OWNED_FR:
            return build_fr_metric(metric_name, device)
        return build_nr_metric(metric_name, device)

    @torch.no_grad()
    def _run_one_pyiqa_metric(
        self,
        metric_name: str,
        device: torch.device,
    ) -> tuple[float, int]:
        metric = self._build_pyiqa_metric(metric_name, device)
        try:
            total = 0.0
            count = 0
            for record in self.pyiqa_records:
                pred = _record_tensor(record, 'pred', device)
                if pred is None:
                    continue
                if metric_name in self._OWNED_FR:
                    gt = _record_tensor(record, 'gt', device)
                    if gt is None:
                        continue
                    vals = metric(pred, gt).view(-1)
                    del gt
                else:
                    vals = metric(pred).view(-1)
                total += float(vals.sum().item())
                count += int(vals.numel())
                del pred, vals
            return total, count
        finally:
            del metric
            _release_metric_memory(device)

    def _compute_pyiqa(self) -> None:
        wanted = (self.fr_metric_names | self.nr_metric_names)
        for metric_name in (name for name in _PYIQA_ORDER if name in wanted):
            try:
                total, count = self._run_one_pyiqa_metric(metric_name, self.device)
            except Exception as error:
                if self.device.type == 'cuda' and _is_oom_error(error):
                    print(f'[WARN] {metric_name} failed on cuda ({error}); retrying on CPU at original resolution.')
                    _release_metric_memory(self.device)
                    try:
                        total, count = self._run_one_pyiqa_metric(metric_name, torch.device('cpu'))
                    except Exception as cpu_error:
                        msg = str(cpu_error)
                        print(f'[WARN] {metric_name} failed on CPU fallback: {msg}')
                        self.failures[metric_name] = msg
                        continue
                else:
                    msg = str(error)
                    print(f'[WARN] {metric_name} failed: {msg}')
                    self.failures[metric_name] = msg
                    continue
            if count > 0:
                self.sums[metric_name] += total
                self.counts[metric_name] += count
            else:
                msg = 'no valid samples'
                print(f'[WARN] {metric_name} failed: {msg}')
                self.failures[metric_name] = msg

    def compute(self, distributed: bool = False) -> dict[str, float]:
        """Return averaged metrics (DDP-aware)."""
        if not self._pyiqa_computed:
            self._compute_pyiqa()
            self._pyiqa_computed = True
        keys = sorted(self.sums.keys())
        if not keys:
            return {}
        if distributed and dist.is_initialized():
            sum_t = torch.tensor([self.sums[k] for k in keys], device=self.device, dtype=torch.float64)
            cnt_t = torch.tensor([self.counts[k] for k in keys], device=self.device, dtype=torch.float64)
            dist.all_reduce(sum_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
            return {k: float(sum_t[i] / max(cnt_t[i].item(), 1.0)) for i, k in enumerate(keys)}
        return {k: self.sums[k] / max(self.counts[k], 1) for k in keys}


__all__ = [
    'UnifiedEvaluator',
    'METRIC_DIRECTIONS',
    'METRIC_ORDER',
    'measure_params_m',
    'measure_latency_fps',
    'measure_gpu_memory_gib',
]
