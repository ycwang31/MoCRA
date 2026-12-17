"""Utility functions: distributed training, metrics, logging, and evaluation."""

from __future__ import annotations

import logging
import math
import os
import random
import tempfile
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity
from tqdm.auto import tqdm


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed(
    backend: str = 'nccl',
    timeout_minutes: int = 180,
) -> tuple[int, int, int]:
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), int(os.environ.get('LOCAL_RANK', 0))
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=timeout_minutes),
        )
        return rank, world_size, local_rank
    return 0, 1, 0


def is_main_process() -> bool:
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def reduce_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_initialized():
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced


def reduce_tensor_dict(
    tensor_dict: dict[str, torch.Tensor],
    average: bool = True,
) -> dict[str, torch.Tensor]:
    if not dist.is_initialized():
        return tensor_dict
    keys = list(tensor_dict.keys())
    values = torch.stack([tensor_dict[key].detach() for key in keys], dim=0)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    if average:
        values /= dist.get_world_size()
    return {key: values[idx] for idx, key in enumerate(keys)}


def all_reduce_scalar_dict(
    scalar_dict: dict[str, float],
    device: torch.device,
    average: bool = False,
) -> dict[str, float]:
    if not scalar_dict:
        return {}
    if not dist.is_initialized():
        return scalar_dict
    keys = list(scalar_dict.keys())
    values = torch.tensor(
        [scalar_dict[key] for key in keys], device=device, dtype=torch.float64,
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    if average:
        values /= dist.get_world_size()
    return {key: values[idx].item() for idx, key in enumerate(keys)}


def calc_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(gt, pred, data_range=255))


def calc_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(structural_similarity(gt, pred, channel_axis=2, data_range=255))


def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dim() == 3 and tensor.shape[0] in (1, 3):
        tensor = tensor.permute(1, 2, 0)
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    return (img * 255).astype(np.uint8)


def _uniform_kernel_2d(window_size: int = 7) -> torch.Tensor:
    return torch.ones(window_size, window_size, dtype=torch.float32) / (window_size ** 2)


def calc_psnr_torch(pred: torch.Tensor, gt: torch.Tensor) -> float:
    pred_q = (pred.clamp(0, 1) * 255).round()
    gt_q = (gt.clamp(0, 1) * 255).round()
    mse = ((pred_q - gt_q) ** 2).float().mean()
    if mse < 1e-10:
        return 100.0
    return float(10.0 * torch.log10(255.0 ** 2 / mse))


def calc_ssim_torch(
    pred: torch.Tensor,
    gt: torch.Tensor,
    window_size: int = 7,
) -> float:
    pred_q = (pred.clamp(0, 1) * 255).round().float().unsqueeze(0)
    gt_q = (gt.clamp(0, 1) * 255).round().float().unsqueeze(0)
    C_dim = pred_q.shape[1]
    kernel = _uniform_kernel_2d(window_size).to(pred.device, dtype=pred_q.dtype)
    kernel = kernel.expand(C_dim, 1, window_size, window_size)
    pad = window_size // 2

    mu1 = F.conv2d(pred_q, kernel, padding=pad, groups=C_dim)
    mu2 = F.conv2d(gt_q, kernel, padding=pad, groups=C_dim)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred_q * pred_q, kernel, padding=pad, groups=C_dim) - mu1_sq
    sigma2_sq = F.conv2d(gt_q * gt_q, kernel, padding=pad, groups=C_dim) - mu2_sq
    sigma12 = F.conv2d(pred_q * gt_q, kernel, padding=pad, groups=C_dim) - mu12

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    ssim_map = ssim_map[:, :, pad:-pad, pad:-pad]
    return float(ssim_map.mean())


def load_model_weights(
    model: nn.Module,
    checkpoint: str | Path,
    map_location: str | torch.device = 'cpu',
) -> str:
    """Load a checkpoint strictly into ``model``; prefers the EMA weights when present.

    Returns the name of the loaded entry ('model_ema', 'model' or 'state_dict').
    """
    ckpt = torch.load(str(checkpoint), map_location=map_location, weights_only=True)
    if isinstance(ckpt, dict) and ckpt.get('model_ema') is not None:
        sd, source = ckpt['model_ema'], 'model_ema'
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        sd, source = ckpt['model'], 'model'
    else:
        sd, source = ckpt, 'state_dict'
    model.load_state_dict(sd)
    return source


@torch.no_grad()
def evaluate_allinone_model(
    model: nn.Module,
    data_loader,
    device: torch.device,
    metric_names: list[str],
    task_name: str | None = None,
    distributed: bool = False,
    save_dir: Path | None = None,
    save_gt_dir: Path | None = None,
    save_frame_whitelist: set[tuple[str, int]] | None = None,
    show_progress: bool = False,
    description: str = 'Evaluation',
    amp_inference: bool = False,
    gpu_metrics: bool = False,
    warmup_batches: int = 5,
    tile_cfg: dict | None = None,
    flow_dir: str | Path | None = None,
    metric_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Single-task evaluator; call once per task and aggregate outside.

    Args:
        model: model under evaluation.
        data_loader: yields batches with keys 'degraded_frames', 'gt', 'task_name',
            'video_name' and 'frame_idx'.
        metric_names: subset of ['psnr', 'ssim', 'lpips', 'musiq', 'maniqa',
            'warperror', 'tlpips', 'fps', 'latency', 'params', 'gpu_mem'].
        task_name: label for logging; the caller pre-filters the loader to one task.
        tile_cfg: {'enabled': bool, 'size': int, 'overlap': int}. When the model
            exposes ``inference_tiled`` and tiling is enabled, the tiled API runs;
            otherwise the standard ``inference`` path runs.
        flow_dir: directory holding precomputed flow .npy files for temporal metrics.
        metric_cache_dir: optional parent directory of temporary full-resolution images
            used by the pyiqa metrics.
    Returns:
        flat dict of scalar metrics, e.g. {'psnr': ..., 'ssim': ..., 'total_frames': N}.
    """
    raw_model = model.module if hasattr(model, 'module') else model
    metric_set = {name.lower() for name in metric_names}
    use_timing = bool(metric_set & {'fps', 'latency'})
    use_cuda_timing = use_timing and device.type == 'cuda'
    use_gpu_mem = 'gpu_mem' in metric_set and device.type == 'cuda'

    from metrics import UnifiedEvaluator
    extra_evaluator = UnifiedEvaluator(
        metric_names=metric_set,
        device=device,
        flow_dir=flow_dir,
    )

    metric_sums = {
        'psnr_sum': 0.0,
        'ssim_sum': 0.0,
        'elapsed_ms_sum': 0.0,
        'frame_count': 0.0,
        'timing_frame_count': 0.0,
        'gpu_mem_peak_bytes': 0.0,
    }

    iterator = data_loader
    if show_progress:
        desc = description if task_name is None else f'{description} [{task_name}]'
        iterator = tqdm(data_loader, desc=desc, leave=False)

    tile_enabled = bool(tile_cfg and tile_cfg.get('enabled'))
    tile_size = int(tile_cfg.get('size', 1024)) if tile_cfg else 1024
    tile_overlap = int(tile_cfg.get('overlap', 64)) if tile_cfg else 64
    has_tiled = tile_enabled and hasattr(raw_model, 'inference_tiled')

    if use_gpu_mem:
        torch.cuda.reset_peak_memory_stats(device)

    metric_tmp_ctx = None
    metric_pred_dir: Path | None = None
    metric_gt_dir: Path | None = None
    metric_cache_count = 0
    if extra_evaluator.needs_cached_frames():
        cache_parent = Path(metric_cache_dir) if metric_cache_dir is not None else None
        if cache_parent is not None:
            cache_parent.mkdir(parents=True, exist_ok=True)
        metric_tmp_ctx = tempfile.TemporaryDirectory(
            prefix=f'{task_name or "task"}_',
            dir=str(cache_parent) if cache_parent is not None else None,
        )
        metric_pred_dir = Path(metric_tmp_ctx.name) / 'pred'
        metric_gt_dir = Path(metric_tmp_ctx.name) / 'gt'
        metric_pred_dir.mkdir(parents=True, exist_ok=True)
        metric_gt_dir.mkdir(parents=True, exist_ok=True)

    batch_idx = 0
    try:
        for batch in iterator:
            degraded = batch['degraded_frames'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)
            _, _, _, target_h, target_w = degraded.shape

            is_warmup = use_timing and batch_idx < warmup_batches

            if use_cuda_timing:
                torch.cuda.synchronize(device)
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            elif use_timing:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                start_time = time.perf_counter()

            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp_inference):
                if has_tiled:
                    output = raw_model.inference_tiled(
                        degraded, target_h=target_h, target_w=target_w,
                        tile_size=tile_size, overlap=tile_overlap,
                    )
                else:
                    output = raw_model.inference(
                        degraded, target_h=target_h, target_w=target_w,
                    )

            elapsed_ms = 0.0
            if use_cuda_timing:
                end_event.record()
                torch.cuda.synchronize(device)
                elapsed_ms = float(start_event.elapsed_time(end_event))
            elif use_timing:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            output = output.float().clamp(0.0, 1.0)
            batch_size = int(output.shape[0])
            metric_sums['frame_count'] += batch_size
            if not is_warmup:
                metric_sums['elapsed_ms_sum'] += elapsed_ms
                metric_sums['timing_frame_count'] += batch_size

            video_names = batch.get('video_name', [None] * batch_size)
            frame_indices = batch.get('frame_idx', [None] * batch_size)
            for idx in range(batch_size):
                pred_np: np.ndarray | None = None
                gt_np: np.ndarray | None = None
                if gpu_metrics:
                    if 'psnr' in metric_set:
                        metric_sums['psnr_sum'] += calc_psnr_torch(output[idx], gt[idx])
                    if 'ssim' in metric_set:
                        metric_sums['ssim_sum'] += calc_ssim_torch(output[idx], gt[idx])
                else:
                    pred_np = tensor_to_uint8(output[idx])
                    gt_np = tensor_to_uint8(gt[idx])
                    if 'psnr' in metric_set:
                        metric_sums['psnr_sum'] += calc_psnr(pred_np, gt_np)
                    if 'ssim' in metric_set:
                        metric_sums['ssim_sum'] += calc_ssim(pred_np, gt_np)

                needs_io = save_dir is not None or save_gt_dir is not None or metric_pred_dir is not None
                if needs_io:
                    video_name = video_names[idx] if not isinstance(video_names, torch.Tensor) else None
                    frame_idx = int(frame_indices[idx]) if not isinstance(frame_indices, list) or frame_indices[idx] is not None else None
                    pred_np_io = tensor_to_uint8(output[idx]) if pred_np is None else pred_np
                    gt_np_io = tensor_to_uint8(gt[idx]) if gt_np is None else gt_np
                else:
                    video_name = None
                    frame_idx = None
                    pred_np_io = None
                    gt_np_io = None

                allow_save = (
                    save_frame_whitelist is None
                    or (str(video_name), frame_idx) in save_frame_whitelist
                )
                if save_dir is not None and pred_np_io is not None and allow_save:
                    video_dir = save_dir / str(video_name)
                    video_dir.mkdir(parents=True, exist_ok=True)
                    save_path = video_dir / f'{frame_idx:05d}.png'
                    pred_bgr = cv2.cvtColor(pred_np_io, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(save_path), pred_bgr)
                if save_gt_dir is not None and gt_np_io is not None and allow_save:
                    gt_video_dir = save_gt_dir / str(video_name)
                    gt_video_dir.mkdir(parents=True, exist_ok=True)
                    gt_path = gt_video_dir / f'{frame_idx:05d}.png'
                    gt_bgr = cv2.cvtColor(gt_np_io, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(gt_path), gt_bgr)

                metric_pred_path: Path | None = None
                metric_gt_path: Path | None = None
                if metric_pred_dir is not None and pred_np_io is not None and gt_np_io is not None:
                    metric_name = f'{metric_cache_count:08d}.png'
                    metric_pred_path = metric_pred_dir / metric_name
                    metric_gt_path = metric_gt_dir / metric_name if metric_gt_dir is not None else None
                    cv2.imwrite(str(metric_pred_path), cv2.cvtColor(pred_np_io, cv2.COLOR_RGB2BGR))
                    if metric_gt_path is not None:
                        cv2.imwrite(str(metric_gt_path), cv2.cvtColor(gt_np_io, cv2.COLOR_RGB2BGR))
                    metric_cache_count += 1

                if extra_evaluator.has_any():
                    vn = video_names[idx] if not isinstance(video_names, torch.Tensor) else None
                    fi = int(frame_indices[idx]) if not isinstance(frame_indices, list) or frame_indices[idx] is not None else None
                    extra_evaluator.update(
                        pred=output[idx:idx + 1],
                        gt=gt[idx:idx + 1],
                        video_name=vn,
                        frame_idx=fi,
                        pred_path=metric_pred_path,
                        gt_path=metric_gt_path,
                    )

            del degraded, gt, output
            if device.type == 'cuda' and extra_evaluator.needs_cached_frames():
                torch.cuda.empty_cache()
            batch_idx += 1

        if use_gpu_mem:
            metric_sums['gpu_mem_peak_bytes'] = float(torch.cuda.max_memory_allocated(device))
    except Exception:
        if metric_tmp_ctx is not None:
            metric_tmp_ctx.cleanup()
        raise

    if distributed and dist.is_initialized():
        reduced = torch.tensor(
            [
                metric_sums['psnr_sum'],
                metric_sums['ssim_sum'],
                metric_sums['elapsed_ms_sum'],
                metric_sums['frame_count'],
                metric_sums['timing_frame_count'],
                metric_sums['gpu_mem_peak_bytes'],
            ],
            device=device, dtype=torch.float64,
        )
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        metric_sums.update({
            'psnr_sum': reduced[0].item(),
            'ssim_sum': reduced[1].item(),
            'elapsed_ms_sum': reduced[2].item(),
            'frame_count': reduced[3].item(),
            'timing_frame_count': reduced[4].item(),
            'gpu_mem_peak_bytes': reduced[5].item() / max(dist.get_world_size(), 1),
        })

    frame_count = max(int(metric_sums['frame_count']), 0)
    timing_frame_count = max(int(metric_sums['timing_frame_count']), 0)
    elapsed_ms_sum = metric_sums['elapsed_ms_sum']

    results: dict[str, Any] = {
        'total_frames': frame_count,
        'psnr': None,
        'ssim': None,
        'lpips': None,
        'fps': None,
        'latency': None,
        'gpu_mem': None,
    }

    if frame_count > 0:
        if 'psnr' in metric_set:
            results['psnr'] = metric_sums['psnr_sum'] / frame_count
        if 'ssim' in metric_set:
            results['ssim'] = metric_sums['ssim_sum'] / frame_count
        if use_timing and elapsed_ms_sum > 0 and timing_frame_count > 0:
            if 'fps' in metric_set:
                results['fps'] = timing_frame_count * 1000.0 / elapsed_ms_sum
            if 'latency' in metric_set:
                results['latency'] = elapsed_ms_sum / timing_frame_count
    if use_gpu_mem:
        results['gpu_mem'] = metric_sums['gpu_mem_peak_bytes'] / (1024 ** 3)

    try:
        extra = extra_evaluator.compute(distributed=distributed)
        for k, v in extra.items():
            if results.get(k) is None:
                results[k] = v
        if extra_evaluator.failures:
            results['metric_failures'] = dict(extra_evaluator.failures)
        return results
    finally:
        if metric_tmp_ctx is not None:
            metric_tmp_ctx.cleanup()


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_iters: int,
    total_iters: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(current_iter: int) -> float:
        if current_iter < warmup_iters:
            return current_iter / max(1, warmup_iters)
        progress = (current_iter - warmup_iters) / max(1, total_iters - warmup_iters)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential moving average of model parameters.

    - ``update()`` runs on every rank after each optimizer step; DDP keeps the
      parameters identical across ranks, so the shadow stays in sync without any
      collective.
    - Training weights are never overwritten: validation swaps the EMA weights
      in with the ``swap()`` context and restores the originals on exit.
    - Checkpoint layout: 'model' is always the raw training weights; 'model_ema'
      is the full state_dict returned by ``ema_state_dict()`` (EMA parameters,
      current buffers), loadable directly with ``load_state_dict``.
    - The shadow is kept in float32.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f'EMA decay must be in (0, 1), got {decay}')
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone().float()
            for name, p in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            shadow = self.shadow.get(name)
            if shadow is None:
                raise KeyError(f'EMA shadow missing parameter "{name}" — model structure changed mid-training?')
            shadow.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def ema_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Full state_dict whose parameter entries hold their EMA values.

        Shared parameters (adapters reference backbone linears and the atom
        pool) appear under several alias keys in the state_dict, and
        ``load_state_dict`` writes each key in order. Every alias key is
        therefore overwritten with the same shadow so that no alias restores a
        raw value.
        """
        id_to_shadow: dict[int, torch.Tensor] = {}
        for name, p in model.named_parameters():
            shadow = self.shadow.get(name)
            if shadow is None:
                raise KeyError(f'EMA shadow missing parameter "{name}"')
            id_to_shadow[id(p)] = shadow
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for name, p in model.named_parameters(remove_duplicate=False):
            shadow = id_to_shadow.get(id(p))
            if shadow is not None:
                sd[name] = shadow.to(p.dtype).clone()
        return sd

    def load(self, ema_sd: dict[str, torch.Tensor]) -> list[str]:
        """Restore the shadow from a saved ``model_ema`` state_dict.

        Returns the shadow keys not found in ``ema_sd`` (empty means exact).
        """
        missing = []
        for name in self.shadow:
            if name in ema_sd:
                self.shadow[name] = ema_sd[name].detach().clone().float()
            else:
                missing.append(name)
        return missing

    @contextmanager
    def swap(self, model: nn.Module) -> Iterator[None]:
        """Temporarily load the EMA weights into ``model``; restore them on exit."""
        with torch.no_grad():
            backup = {
                name: p.detach().clone()
                for name, p in model.named_parameters() if name in self.shadow
            }
            for name, p in model.named_parameters():
                if name in self.shadow:
                    p.copy_(self.shadow[name].to(p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])


def setup_logger(
    name: str = 'allinone',
    log_dir: str | Path | None = None,
    log_filename: str = 'train.log',
    level: int = logging.INFO,
) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        '[%(asctime)s][%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_dir / log_filename), encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)
