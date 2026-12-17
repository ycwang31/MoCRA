"""Real-world 4K video restoration evaluation with no-reference IQA metrics.

Pipeline:
    1. Load a directory of frame-sequence clips (no GT required).
    2. Run model.inference (tiled when available).
    3. Compute the no-reference metrics MUSIQ and MANIQA on both the degraded
       input and the restored output.
    4. Emit ``nriqa_metrics.json`` and a readable ``nriqa_metrics.txt`` with
       per-clip and mean rows.

Usage:
    python test_realworld.py \\
        --config configs/4kbenchmark.yaml \\
        --checkpoint path/to/checkpoint.pth \\
        --task dehaze \\
        --video_dir ./real_world_clips/dehaze \\
        --save_images
"""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm.auto import tqdm

from data import ALL_TASKS
from metrics.nr_metrics import NR_METRICS, NR_METRIC_DIRECTIONS, build_nr_metric
from models import MoCRANet
from utils import load_model_weights

MODEL_NAME = 'mocra_net'


NR_LOWER_BETTER: dict[str, bool] = {
    name: NR_METRIC_DIRECTIONS[name] == '↓' for name in NR_METRICS
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Real-world 4K all-in-one restoration evaluation')
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--task', type=str, default='dehaze', choices=list(ALL_TASKS),
                   help='Task label for the report.')
    p.add_argument('--video_dir', type=str, required=True,
                   help='Directory containing per-clip subdirectories of frames.')
    p.add_argument('--output_dir', type=str, default=None)
    p.add_argument('--save_images', action='store_true')
    p.add_argument('--samples_per_clip', type=int, default=0,
                   help='Frames sampled per clip (0 = all valid frames).')
    p.add_argument('--metrics', type=str, nargs='+',
                   default=['musiq', 'maniqa'],
                   choices=list(NR_METRICS))
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg: dict, checkpoint: str, device: torch.device) -> nn.Module:
    model = MoCRANet(**cfg['model'])
    source = load_model_weights(model, checkpoint, map_location=device)
    if source == 'model_ema':
        print('[INFO] Loading EMA weights (model_ema) from checkpoint.')
    model.to(device)
    model.eval()
    return model


def scan_clips(video_dir: Path, num_frames: int, samples_per_clip: int) -> list[dict]:
    half_t = num_frames // 2
    clips = []
    for clip_dir in sorted(video_dir.iterdir()):
        if not clip_dir.is_dir():
            continue
        frames = sorted(
            p for p in clip_dir.iterdir()
            if p.suffix.lower() in ('.png', '.jpg', '.jpeg')
        )
        n = len(frames)
        if n < num_frames:
            print(f'[WARN] Clip {clip_dir.name}: {n} frames < {num_frames}, skipping.')
            continue
        v_start = half_t
        v_end = n - half_t - 1
        n_valid = v_end - v_start + 1
        if samples_per_clip <= 0 or samples_per_clip >= n_valid:
            indices = list(range(v_start, v_end + 1))
        elif samples_per_clip == 1:
            indices = [(v_start + v_end) // 2]
        else:
            indices = [
                v_start + round(i * (n_valid - 1) / (samples_per_clip - 1))
                for i in range(samples_per_clip)
            ]
        clips.append({
            'name': clip_dir.name, 'dir': clip_dir,
            'center_indices': indices, 'n_frames': n, 'ext': frames[0].suffix,
        })
    return clips


def load_window(clip_dir: Path, center_idx: int, half_t: int, ext: str,
                device: torch.device) -> torch.Tensor:
    frames = []
    for t in range(center_idx - half_t, center_idx + half_t + 1):
        path = clip_dir / f'{t:05d}{ext}'
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(frames).unsqueeze(0).to(device)


def _release_metric_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def _is_oom_error(error: Exception) -> bool:
    text = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or 'out of memory' in text or 'cuda oom' in text


@torch.no_grad()
def _compute_nr_pair_once(
    degraded: torch.Tensor,
    restored: torch.Tensor,
    metric_name: str,
    device: torch.device,
) -> tuple[float, float]:
    metric = build_nr_metric(metric_name, device)
    try:
        degraded_on_device = degraded.to(device, non_blocking=device.type == 'cuda')
        restored_on_device = restored.to(device, non_blocking=device.type == 'cuda')
        degraded_score = float(metric(degraded_on_device).item())
        restored_score = float(metric(restored_on_device).item())
        del degraded_on_device, restored_on_device
        return degraded_score, restored_score
    finally:
        del metric
        _release_metric_memory(device)


@torch.no_grad()
def compute_nr_pair_scores(
    degraded: torch.Tensor,
    restored: torch.Tensor,
    metric_names: list[str],
    device: torch.device,
) -> tuple[dict[str, float], dict[str, float]]:
    degraded_scores = {}
    restored_scores = {}
    for name in metric_names:
        try:
            d_score, r_score = _compute_nr_pair_once(degraded, restored, name, device)
        except Exception as e:
            if device.type == 'cuda' and _is_oom_error(e):
                print(f'  [WARN] {name} failed on cuda ({e}); retrying on CPU at original resolution.')
                _release_metric_memory(device)
                try:
                    d_score, r_score = _compute_nr_pair_once(
                        degraded.cpu(), restored.cpu(), name, torch.device('cpu'),
                    )
                except Exception as cpu_error:
                    print(f'  [WARN] {name} failed on CPU fallback: {cpu_error}')
                    d_score, r_score = float('nan'), float('nan')
            else:
                print(f'  [WARN] {name} failed: {e}')
                d_score, r_score = float('nan'), float('nan')
        degraded_scores[name] = d_score
        restored_scores[name] = r_score
    return degraded_scores, restored_scores


def _delta_str(degraded: float, restored: float, lower_better: bool) -> str:
    if abs(degraded) < 1e-8:
        return '  N/A'
    pct = (restored - degraded) / abs(degraded) * 100
    improved = (pct < 0) if lower_better else (pct > 0)
    arrow = '✓' if improved else '✗'
    return f'{pct:+.1f}% {arrow}'


def format_results_table(clip_results: list[dict], metric_names: list[str],
                         model_name: str, task: str) -> str:
    col_w = 19
    lines = ['']
    sep = '=' * (15 + len(metric_names) * (col_w + 2))
    lines.append(sep)
    lines.append(f'Real-world NR-IQA — Model: {model_name} | Task: {task}')
    lines.append(sep)
    hdr = f'{"Clip":>6s} {"Sampled":>8s}'
    for m in metric_names:
        arrow = '↓' if NR_LOWER_BETTER[m] else '↑'
        hdr += f'  {(m.upper() + arrow):>{col_w}s}'
    lines.append(hdr)
    sub = f'{"":>6s} {"":>8s}'
    for _ in metric_names:
        sub += f'  {"degraded → restored":>{col_w}s}'
    lines.append(sub)
    lines.append('-' * len(sep))
    for r in clip_results:
        row = f'{r["clip"]:>6s} {r["n_sampled"]:>4d}/{r["n_frames"]:<4d}'
        for m in metric_names:
            d_val = r[f'degraded_{m}']
            r_val = r[f'restored_{m}']
            cell = f'{d_val:.2f} → {r_val:.2f}'
            row += f'  {cell:>{col_w}s}'
        lines.append(row)
    lines.append('-' * len(sep))
    total_sampled = sum(r['n_sampled'] for r in clip_results)
    mean_row = f'{"Mean":>6s} {total_sampled:>8d}'
    delta_row = f'{"Delta":>6s} {"":>8s}'
    for m in metric_names:
        d_avg = float(np.nanmean([r[f'degraded_{m}'] for r in clip_results]))
        r_avg = float(np.nanmean([r[f'restored_{m}'] for r in clip_results]))
        cell = f'{d_avg:.2f} → {r_avg:.2f}'
        delta_cell = _delta_str(d_avg, r_avg, NR_LOWER_BETTER[m])
        mean_row += f'  {cell:>{col_w}s}'
        delta_row += f'  {delta_cell:>{col_w}s}'
    lines.append(mean_row)
    lines.append(delta_row)
    lines.append(sep)
    return '\n'.join(lines)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = build_model(cfg, args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Model [{MODEL_NAME}] loaded — {n_params:.2f}M params')

    print(f'NR-IQA metrics will be loaded serially: {args.metrics}\n')

    video_dir = Path(args.video_dir)
    num_frames = cfg['data']['num_frames']
    clips = scan_clips(video_dir, num_frames, args.samples_per_clip)
    if not clips:
        print(f'[ERROR] No valid clips in {video_dir}')
        return
    total = sum(len(c['center_indices']) for c in clips)
    print(f'Found {len(clips)} clips, {total} sampled frames\n')

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        base = Path(cfg.get('test', {}).get('output_dir', './results/realworld'))
        output_dir = base / f'{MODEL_NAME}_{args.task}_realworld'
    output_dir.mkdir(parents=True, exist_ok=True)
    save_dir = output_dir / 'restored' if args.save_images else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    tile_cfg = cfg.get('eval', {}).get('tile', {})
    tile_enabled = bool(tile_cfg.get('enabled'))
    tile_size = int(tile_cfg.get('size', 1024))
    tile_overlap = int(tile_cfg.get('overlap', 64))
    has_tiled = tile_enabled and hasattr(model, 'inference_tiled')

    half_t = num_frames // 2
    clip_results: list[dict] = []
    pbar = tqdm(total=total, desc=f'NR-IQA [{args.task}]')

    for clip in clips:
        deg_scores: dict[str, list[float]] = {m: [] for m in args.metrics}
        res_scores: dict[str, list[float]] = {m: [] for m in args.metrics}

        for center_idx in clip['center_indices']:
            window = load_window(clip['dir'], center_idx, half_t, clip['ext'], device)
            center_in = window[:, half_t]
            _, _, H, W = center_in.shape

            with torch.amp.autocast('cuda', dtype=torch.float16):
                if has_tiled:
                    restored = model.inference_tiled(
                        window, target_h=H, target_w=W,
                        tile_size=tile_size, overlap=tile_overlap,
                    )
                else:
                    restored = model.inference(window, target_h=H, target_w=W)
            restored = restored.float().clamp(0, 1)

            d_scores, r_scores = compute_nr_pair_scores(center_in, restored, args.metrics, device)
            for m in args.metrics:
                deg_scores[m].append(d_scores[m])
                res_scores[m].append(r_scores[m])

            if save_dir:
                cs = save_dir / clip['name']
                cs.mkdir(parents=True, exist_ok=True)
                img_np = (restored[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                cv2.imwrite(str(cs / f'{center_idx:05d}.png'),
                            cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

            del window, center_in
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            pbar.update(1)

        result = {
            'clip': clip['name'], 'n_frames': clip['n_frames'],
            'n_sampled': len(clip['center_indices']),
        }
        for m in args.metrics:
            result[f'degraded_{m}'] = float(np.nanmean(deg_scores[m]))
            result[f'restored_{m}'] = float(np.nanmean(res_scores[m]))
        clip_results.append(result)
    pbar.close()

    table = format_results_table(clip_results, args.metrics, MODEL_NAME, args.task)
    print(table)

    summary = {
        'model': MODEL_NAME, 'task': args.task,
        'checkpoint': args.checkpoint, 'config': args.config,
        'video_dir': str(video_dir),
        'samples_per_clip': args.samples_per_clip,
        'metrics': args.metrics,
        'tile_enabled': has_tiled,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'overall': {}, 'per_clip': clip_results,
    }
    for m in args.metrics:
        summary['overall'][f'degraded_{m}'] = float(np.nanmean([r[f'degraded_{m}'] for r in clip_results]))
        summary['overall'][f'restored_{m}'] = float(np.nanmean([r[f'restored_{m}'] for r in clip_results]))
    json_path = output_dir / 'nriqa_metrics.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    txt_path = output_dir / 'nriqa_metrics.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f'Model: {MODEL_NAME}\nTask: {args.task}\nCheckpoint: {args.checkpoint}\n')
        f.write(f'Video dir: {video_dir}\nSamples per clip: {args.samples_per_clip}\n')
        f.write(f'Tile inference: {has_tiled} (size={tile_size}, overlap={tile_overlap})\n')
        f.write(f'Timestamp: {summary["timestamp"]}\n')
        f.write(table + '\n')

    print(f'\nMetrics → {json_path}')
    print(f'Metrics → {txt_path}')
    if save_dir:
        print(f'Restored frames → {save_dir}')


if __name__ == '__main__':
    main()
