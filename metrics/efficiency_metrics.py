"""Efficiency metrics: parameters, latency, FPS and GPU memory.

Parameters, latency/FPS and peak GPU memory are measured once per model at a
single resolution by ``test.py``. FPS, latency and GPU memory measured during
the data loop are produced by ``utils.evaluate_allinone_model``.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn


def measure_params_m(model: nn.Module) -> float:
    """Total number of parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def measure_latency_fps(
    model: nn.Module,
    num_frames: int,
    height: int,
    width: int,
    device: torch.device,
    warmup: int = 5,
    repeats: int = 20,
    use_tiled: bool = True,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> tuple[float, float] | tuple[None, None]:
    """Measure inference latency (ms/frame) and FPS at the given resolution.

    Returns (latency_ms, fps); (None, None) if the model lacks ``inference``.
    """
    raw = model.module if hasattr(model, 'module') else model
    if not hasattr(raw, 'inference'):
        return None, None
    raw.eval()
    has_tiled = use_tiled and hasattr(raw, 'inference_tiled')

    dummy = torch.randn(1, num_frames, 3, height, width, device=device)

    for _ in range(warmup):
        if has_tiled:
            _ = raw.inference_tiled(dummy, target_h=height, target_w=width,
                                    tile_size=tile_size, overlap=tile_overlap)
        else:
            _ = raw.inference(dummy, target_h=height, target_w=width)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    if device.type == 'cuda':
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            if has_tiled:
                _ = raw.inference_tiled(dummy, target_h=height, target_w=width,
                                        tile_size=tile_size, overlap=tile_overlap)
            else:
                _ = raw.inference(dummy, target_h=height, target_w=width)
        end.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start.elapsed_time(end)) / repeats
    else:
        t0 = time.perf_counter()
        for _ in range(repeats):
            if has_tiled:
                _ = raw.inference_tiled(dummy, target_h=height, target_w=width,
                                        tile_size=tile_size, overlap=tile_overlap)
            else:
                _ = raw.inference(dummy, target_h=height, target_w=width)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else float('inf')
    return elapsed_ms, fps


def measure_gpu_memory_gib(
    model: nn.Module,
    num_frames: int,
    height: int,
    width: int,
    device: torch.device,
    use_tiled: bool = True,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> float | None:
    """Peak GPU memory during a single inference pass, in GiB."""
    if device.type != 'cuda':
        return None
    raw = model.module if hasattr(model, 'module') else model
    if not hasattr(raw, 'inference'):
        return None
    raw.eval()
    has_tiled = use_tiled and hasattr(raw, 'inference_tiled')

    dummy = torch.randn(1, num_frames, 3, height, width, device=device)

    with torch.no_grad():
        if has_tiled:
            _ = raw.inference_tiled(dummy, target_h=height, target_w=width,
                                    tile_size=tile_size, overlap=tile_overlap)
        else:
            _ = raw.inference(dummy, target_h=height, target_w=width)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        if has_tiled:
            _ = raw.inference_tiled(dummy, target_h=height, target_w=width,
                                    tile_size=tile_size, overlap=tile_overlap)
        else:
            _ = raw.inference(dummy, target_h=height, target_w=width)
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3)
