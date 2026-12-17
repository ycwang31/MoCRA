"""Evaluation script of MoCRA on the paired benchmark.

Supports per-task evaluation (``--task dehaze/derain/denoise/lowlight``) or
joint evaluation (``--task all``) with a markdown summary that lists per-task
and mean metrics in the canonical order.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from data import ALL_TASKS, VideoAllInOneDataset
from metrics import (
    METRIC_DIRECTIONS,
    METRIC_ORDER,
    measure_gpu_memory_gib,
    measure_latency_fps,
    measure_params_m,
)
from models import MoCRANet
from utils import evaluate_allinone_model, load_model_weights

logger = logging.getLogger('allinone')
MODEL_NAME = 'mocra_net'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='MoCRA evaluation')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--task', type=str, default='all',
                        choices=['all', *ALL_TASKS],
                        help="Task to evaluate. 'all' loops over the YAML task_list.")
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--save_images', nargs='?', type=int, const=-1, default=None, metavar='N',
                        help='Save predicted frames to output_dir. Without a value all frames are '
                             'saved; with N only the N centremost frames of each video are saved. '
                             'Metrics always use all frames.')
    parser.add_argument('--efficiency_size', type=str, default=None,
                        help='HxW of the efficiency measurement (default: eval.efficiency_size).')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Cap per-task test sample count (overrides YAML eval.max_samples).')
    return parser.parse_args()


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


def build_test_loader_for_task(
    cfg: dict, task: str, max_samples: int | None,
) -> DataLoader:
    data_cfg = cfg['data']
    split_name = data_cfg.get('test_split', 'Test')
    base = VideoAllInOneDataset(
        root=data_cfg['dataset_root'], split=split_name,
        task_list=[task], num_frames=data_cfg['num_frames'], crop_size=0,
    )
    dataset = base
    if max_samples is not None:
        cap = min(int(max_samples), len(base))
        dataset = Subset(base, list(range(cap)))

    nw = int(data_cfg.get('test_num_workers', 0))
    kw = dict(
        dataset=dataset, batch_size=1, shuffle=False,
        num_workers=nw, pin_memory=data_cfg.get('pin_memory', True),
        drop_last=False,
    )
    if nw > 0:
        kw['persistent_workers'] = data_cfg.get('persistent_workers', False)
    return DataLoader(**kw)


def build_center_frame_whitelist(loader: DataLoader, k: int) -> set[tuple[str, int]]:
    """Keep only the k centremost predicted frames per video.

    Backs ``--save_images N``; a video with fewer than k centre frames keeps
    all of them. Metrics are unaffected because they use ``metric_cache_dir``.
    """
    ds = loader.dataset
    base = ds.dataset if isinstance(ds, Subset) else ds
    by_video: dict[str, list[int]] = defaultdict(list)
    for s in base.samples:
        by_video[str(s['video_name'])].append(int(s['center_idx']))
    whitelist: set[tuple[str, int]] = set()
    for video, centers in by_video.items():
        centers = sorted(set(centers))
        start = 0 if len(centers) <= k else (len(centers) - k) // 2
        for c in centers[start:start + k]:
            whitelist.add((video, c))
    return whitelist


def _format_metric(value, metric_name: str) -> str:
    if value is None:
        return '—'
    if metric_name in ('psnr', 'params', 'fps', 'gpu_mem', 'latency'):
        return f'{value:.2f}'
    return f'{value:.4f}'


_EFFICIENCY_METRICS = {'params', 'fps', 'gpu_mem', 'latency'}


def _build_markdown_table(
    per_task: dict[str, dict],
    overall_efficiency: dict[str, float | None],
    metric_names: list[str],
) -> str:
    """Paper-friendly markdown tables: per-task quality rows, then model-level efficiency."""
    quality = [m for m in METRIC_ORDER if m in metric_names and m not in _EFFICIENCY_METRICS]
    efficiency = [m for m in METRIC_ORDER if m in metric_names and m in _EFFICIENCY_METRICS]

    lines: list[str] = []
    lines.append('## Per-task Quality Metrics')
    lines.append('')
    header = '| Task | ' + ' | '.join(
        f'{m.upper()}{METRIC_DIRECTIONS.get(m, "")}' for m in quality
    ) + ' |'
    sep = '|' + '|'.join(['---'] * (len(quality) + 1)) + '|'
    lines.append(header)
    lines.append(sep)
    for task, res in per_task.items():
        row = '| ' + task + ' | ' + ' | '.join(
            _format_metric(res.get(m), m) for m in quality
        ) + ' |'
        lines.append(row)

    if len(per_task) > 1:
        mean_row_cells = []
        for m in quality:
            vals = [res.get(m) for res in per_task.values() if res.get(m) is not None]
            mean_row_cells.append(_format_metric(sum(vals) / len(vals) if vals else None, m))
        lines.append('| **Mean** | ' + ' | '.join(f'**{c}**' for c in mean_row_cells) + ' |')

    if efficiency:
        lines.append('')
        lines.append('## Efficiency (model-level)')
        lines.append('')
        lines.append('| Metric | Value |')
        lines.append('|---|---|')
        for m in efficiency:
            value = overall_efficiency.get(m)
            arrow = METRIC_DIRECTIONS.get(m, '')
            lines.append(f'| {m.upper()}{arrow} | {_format_metric(value, m)} |')

    return '\n'.join(lines)


@torch.no_grad()
def test(cfg: dict, args: argparse.Namespace) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg, args.checkpoint, device)
    params_m = measure_params_m(model)
    print(f'Model [{MODEL_NAME}] loaded — {params_m:.2f}M params')

    eval_cfg = cfg.get('eval', {})
    metric_names = [m.lower() for m in eval_cfg.get(
        'metrics', [
            'psnr', 'ssim', 'lpips', 'musiq', 'maniqa',
            'warperror', 'tlpips', 'params', 'fps', 'gpu_mem', 'latency',
        ],
    )]
    tile_cfg = eval_cfg.get('tile')
    eff_size = (
        tuple(int(x) for x in args.efficiency_size.split('x'))
        if args.efficiency_size else tuple(eval_cfg.get('efficiency_size', [2160, 3840]))
    )
    eff_h, eff_w = int(eff_size[0]), int(eff_size[1])
    num_frames = cfg['data']['num_frames']
    max_samples = args.max_samples if args.max_samples is not None else eval_cfg.get('max_samples')

    use_tiled = bool(tile_cfg and tile_cfg.get('enabled'))
    tile_size = int(tile_cfg.get('size', 1024)) if tile_cfg else 1024
    tile_overlap = int(tile_cfg.get('overlap', 64)) if tile_cfg else 64

    overall_efficiency: dict[str, float | None] = {'params': params_m}
    if any(m in metric_names for m in ('fps', 'latency')):
        latency, fps = measure_latency_fps(
            model, num_frames, eff_h, eff_w, device,
            warmup=5, repeats=20,
            use_tiled=use_tiled, tile_size=tile_size, tile_overlap=tile_overlap,
        )
        if 'fps' in metric_names:
            overall_efficiency['fps'] = fps
        if 'latency' in metric_names:
            overall_efficiency['latency'] = latency
        if fps is not None:
            print(f'FPS @ {eff_h}x{eff_w}: {fps:.2f} ({latency:.2f} ms/frame)')
    if 'gpu_mem' in metric_names:
        overall_efficiency['gpu_mem'] = measure_gpu_memory_gib(
            model, num_frames, eff_h, eff_w, device,
            use_tiled=use_tiled, tile_size=tile_size, tile_overlap=tile_overlap,
        )
        if overall_efficiency['gpu_mem'] is not None:
            print(f'GPU memory @ {eff_h}x{eff_w}: {overall_efficiency["gpu_mem"]:.2f} GiB')

    task_list = (
        cfg['data'].get('task_list', list(ALL_TASKS)) if args.task == 'all' else [args.task]
    )

    output_dir = (
        Path(args.output_dir) if args.output_dir else
        Path(cfg['test']['output_dir']) / MODEL_NAME
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    si = args.save_images
    if si is None:
        save_images = bool(cfg['test'].get('save_images', False))
        save_center_k = None
    else:
        save_images = True
        save_center_k = si if si > 0 else None
    save_dir_base = output_dir if save_images else None

    per_task_results: dict[str, dict] = {}
    for task in task_list:
        print(f'\n=== Evaluating task: {task} ===')
        loader = build_test_loader_for_task(cfg, task, max_samples)
        save_dir = (save_dir_base / task) if save_dir_base is not None else None
        if save_dir is not None:
            (save_dir / 'pred').mkdir(parents=True, exist_ok=True)
        save_whitelist = (
            build_center_frame_whitelist(loader, save_center_k)
            if (save_dir is not None and save_center_k is not None) else None
        )

        per_frame_metrics = [
            m for m in metric_names
            if m not in ('params', 'fps', 'latency', 'gpu_mem')
        ]
        results = evaluate_allinone_model(
            model=model, data_loader=loader, device=device,
            metric_names=per_frame_metrics, task_name=task,
            distributed=False,
            save_dir=(save_dir / 'pred') if save_dir is not None else None,
            save_frame_whitelist=save_whitelist,
            show_progress=True, description='Testing',
            amp_inference=True, gpu_metrics=False,
            tile_cfg=tile_cfg, flow_dir=cfg['data'].get('flow_dir'),
            metric_cache_dir=output_dir / '.metric_cache',
        )
        per_task_results[task] = results

    metrics_record = {
        'model': MODEL_NAME,
        'checkpoint': args.checkpoint,
        'config': args.config,
        'task': args.task,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'efficiency_size': f'{eff_h}x{eff_w}',
        'num_frames': num_frames,
        'efficiency': {k: v for k, v in overall_efficiency.items() if v is not None},
        'per_task': {
            t: {k: v for k, v in r.items() if v is not None}
            for t, r in per_task_results.items()
        },
    }

    if len(per_task_results) > 1:
        means: dict[str, float] = {}
        all_keys = {k for r in per_task_results.values() for k in r if isinstance(r.get(k), (int, float))}
        for k in all_keys:
            vals = [r[k] for r in per_task_results.values() if isinstance(r.get(k), (int, float))]
            if vals and k != 'total_frames':
                means[k] = sum(vals) / len(vals)
            elif k == 'total_frames':
                means[k] = sum(vals)
        metrics_record['mean'] = means

    json_path = output_dir / 'metrics_per_task.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_record, f, indent=2, ensure_ascii=False)

    md_path = output_dir / 'metrics_summary.md'
    md_body = _build_markdown_table(per_task_results, overall_efficiency, metric_names)
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('# 4K All-in-One Restoration — Test Results\n\n')
        f.write(f'**Model**: `{MODEL_NAME}`  \n')
        f.write(f'**Checkpoint**: `{args.checkpoint}`  \n')
        f.write(f'**Config**: `{args.config}`  \n')
        f.write(f'**Efficiency size**: {eff_h}×{eff_w}, T={num_frames}  \n')
        f.write(f'**Timestamp**: {metrics_record["timestamp"]}\n\n')
        f.write(md_body)
        f.write('\n')

    print(f'\nMetrics → {json_path}')
    print(f'Summary → {md_path}\n')
    print(md_body)


if __name__ == '__main__':
    parsed = parse_args()
    cfg = load_config(parsed.config)
    test(cfg, parsed)
