"""Training script of MoCRA (epoch-based, DDP + mixed precision)."""

from __future__ import annotations

import argparse
import logging
import os
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from data import (
    ALL_TASKS,
    VideoAllInOneDataset,
    build_train_sampler,
)
from losses import AllInOneLoss
from models import MoCRANet
from utils import (
    AverageMeter,
    ModelEMA,
    all_reduce_scalar_dict,
    calc_psnr,
    calc_ssim,
    evaluate_allinone_model,
    get_cosine_schedule_with_warmup,
    is_main_process,
    reduce_tensor_dict,
    set_seed,
    setup_distributed,
    setup_logger,
    tensor_to_uint8,
)


MODEL_NAME = 'mocra_net'

logger = logging.getLogger('allinone')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='MoCRA training')
    parser.add_argument('--config', type=str, default='configs/4kbenchmark.yaml')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--load_weights', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--local_rank', type=int, default=0)
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg: dict) -> nn.Module:
    return MoCRANet(
        **cfg['model'],
        grad_checkpoint=cfg['train'].get('gradient_checkpointing', False),
    )


def _project_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else Path(__file__).resolve().parent / p


def build_criterion(cfg: dict) -> AllInOneLoss:
    train_cfg = cfg['train']
    return AllInOneLoss(
        pixel_weight=train_cfg['loss_pixel_weight'],
        grad_weight=train_cfg['loss_grad_weight'],
        coarse_weight=train_cfg['loss_coarse_weight'],
        perc_weight=train_cfg['loss_perc_weight'],
        balance_weight=train_cfg['loss_balance_weight'],
        incoherence_weight=train_cfg['loss_incoherence_weight'],
        alpha_temporal_weight=train_cfg['loss_alpha_temporal_weight'],
        coarse_temporal_weight=train_cfg['loss_coarse_temporal_weight'],
        charbonnier_eps=train_cfg['charbonnier_eps'],
        dew_lambda=train_cfg['dew_lambda'],
        dew_scale=train_cfg['dew_scale'],
        dew_highpass_kernel=train_cfg['dew_highpass_kernel'],
        dew_smooth_kernel=train_cfg['dew_smooth_kernel'],
        coarse_temporal_rho=train_cfg['coarse_temporal_rho'],
        incoherence_top_pairs=train_cfg['incoherence_top_pairs'],
        dinov2_weights_path=_project_path(train_cfg.get('dinov2_weights_path')),
        dinov2_hub_dir=_project_path(train_cfg.get('dinov2_hub_dir')),
    )


def _resolve_role_split(cfg: dict, role: str) -> str:
    return cfg['data'].get(f'{role}_split', role.capitalize())


def build_train_loader(
    cfg: dict, distributed: bool, world_size: int, rank: int,
) -> tuple[VideoAllInOneDataset, DataLoader]:
    data_cfg = cfg['data']
    train_cfg = cfg['train']
    split_name = _resolve_role_split(cfg, 'train')

    dataset = VideoAllInOneDataset(
        root=data_cfg['dataset_root'],
        split=split_name,
        task_list=data_cfg.get('task_list', list(ALL_TASKS)),
        num_frames=data_cfg['num_frames'],
        crop_size=data_cfg['train_crop_size'],
        coarse_short_side=cfg['model'].get('bb_short_side', 512),
    )

    strategy = data_cfg.get('sampling_strategy', 'task_balanced')
    sampler, resolved = build_train_sampler(
        dataset,
        strategy=strategy,
        batch_size=train_cfg['batch_size'],
        num_replicas=world_size,
        rank=rank,
        seed=42,
    )
    if resolved != strategy and is_main_process():
        logger.info(
            'Sampler fallback: requested=%s resolved=%s (world_size=%d, num_tasks=%d). '
            'Enable gradient_accumulation_steps in config to recover task balance.',
            strategy, resolved, world_size, len(dataset.task_list),
        )

    nw = int(data_cfg.get('train_num_workers', 8))
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=data_cfg.get('pin_memory', True),
        drop_last=True,
    )
    if nw > 0:
        loader_kwargs['persistent_workers'] = data_cfg.get('persistent_workers', False)
        if data_cfg.get('prefetch_factor') is not None:
            loader_kwargs['prefetch_factor'] = data_cfg['prefetch_factor']
    return dataset, DataLoader(**loader_kwargs)


def build_val_loader_for_task(
    cfg: dict, task: str, distributed: bool, eval_distributed: bool,
) -> DataLoader:
    """Per-task validation loader (no shuffle, batch_size=1)."""
    data_cfg = cfg['data']
    eval_cfg = cfg.get('eval', {})
    split_name = _resolve_role_split(cfg, 'val')
    base = VideoAllInOneDataset(
        root=data_cfg['dataset_root'], split=split_name,
        task_list=[task], num_frames=data_cfg['num_frames'], crop_size=0,
    )
    max_samples = eval_cfg.get('max_samples')
    dataset = base
    if max_samples is not None:
        cap = min(int(max_samples), len(base))
        dataset = Subset(base, list(range(cap)))

    use_dist_sampler = distributed and eval_distributed
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=False) if use_dist_sampler else None
    nw = int(data_cfg.get('val_num_workers', 4))
    loader_kwargs = dict(
        dataset=dataset, batch_size=1, shuffle=False, sampler=sampler,
        num_workers=nw, pin_memory=data_cfg.get('pin_memory', True), drop_last=False,
    )
    if nw > 0:
        loader_kwargs['persistent_workers'] = data_cfg.get('persistent_workers', False)
    return DataLoader(**loader_kwargs)


def _resolve_exp_dirs(cfg: dict) -> tuple[Path, Path]:
    ckpt_dir = Path(cfg['train']['checkpoint_dir']) / MODEL_NAME
    log_dir = Path(cfg['train']['log_dir']) / MODEL_NAME
    return ckpt_dir, log_dir


def _compute_batch_metrics(
    output: torch.Tensor, gt: torch.Tensor, device: torch.device,
) -> dict[str, float]:
    metric_sums = {'psnr': 0.0, 'ssim': 0.0}
    for i in range(int(output.shape[0])):
        pred_np = tensor_to_uint8(output[i])
        gt_np = tensor_to_uint8(gt[i])
        metric_sums['psnr'] += calc_psnr(pred_np, gt_np)
        metric_sums['ssim'] += calc_ssim(pred_np, gt_np)
    return all_reduce_scalar_dict(metric_sums, device=device, average=False)


def _log_runtime_header(
    cfg: dict, args: argparse.Namespace, device: torch.device,
    rank: int, world_size: int, local_rank: int,
) -> None:
    distributed = world_size > 1
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')
    logger.info(
        'Runtime | rank=%d world=%d distributed=%s local_rank=%d device=%s visible=%s',
        rank, world_size, distributed, local_rank, device, visible,
    )
    logger.info(
        'Training | config=%s model=%s tasks=%s sampling=%s batch_per_gpu=%d effective_batch=%d',
        args.config, MODEL_NAME,
        cfg['data'].get('task_list', list(ALL_TASKS)),
        cfg['data'].get('sampling_strategy', 'task_balanced'),
        cfg['train']['batch_size'],
        cfg['train']['batch_size'] * world_size,
    )
    if not distributed:
        logger.warning(
            'DDP not detected; running single-process. '
            'Use torchrun --nproc_per_node=8 train.py --config %s for 8-GPU DDP.',
            args.config,
        )


def _format_val_log(task: str, m: dict) -> str:
    parts = [f'[{task}]']
    if m.get('psnr') is not None:
        parts.append(f'PSNR={m["psnr"]:.4f}')
    if m.get('ssim') is not None:
        parts.append(f'SSIM={m["ssim"]:.6f}')
    if m.get('fps') is not None:
        parts.append(f'FPS={m["fps"]:.2f}')
    parts.append(f'n={m.get("total_frames", 0)}')
    return ' '.join(parts)


def train(cfg: dict, args: argparse.Namespace) -> None:
    rank, world_size, local_rank = setup_distributed(cfg['distributed']['backend'])
    distributed = world_size > 1
    device = torch.device(f'cuda:{local_rank}') if torch.cuda.is_available() else torch.device('cpu')

    set_seed(args.seed + rank)
    ckpt_dir, log_dir = _resolve_exp_dirs(cfg)

    if is_main_process():
        setup_logger('allinone', log_dir=log_dir, log_filename='train.log')
    else:
        setup_logger('allinone')

    _log_runtime_header(cfg, args, device, rank, world_size, local_rank)
    logger.info('Checkpoint dir: %s', ckpt_dir)
    logger.info('Log dir: %s', log_dir)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info('Model [%s] created — %.2fM params', MODEL_NAME, n_params)

    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=cfg['distributed'].get('find_unused_parameters', False),
        )

    train_cfg = cfg['train']
    val_distributed = bool(train_cfg.get('val_distributed', False))

    criterion = build_criterion(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg['lr'],
        weight_decay=train_cfg['weight_decay'],
    )

    grad_accum_steps = int(train_cfg.get('gradient_accumulation_steps', 1))
    if grad_accum_steps < 1:
        raise ValueError('gradient_accumulation_steps must be >= 1')

    specialization_start_step = int(train_cfg.get('specialization_start_step', 3500))
    routing_anneal_steps = int(train_cfg.get('routing_anneal_steps', 0))
    routing_temp_start = float(train_cfg.get('routing_temp_start', 1.0))
    routing_temp_end = float(train_cfg.get('routing_temp_end', 1.0))
    unwrap_model = model.module if distributed else model
    noise_std_init = float(cfg.get('model', {}).get('dca_noise_std', 0.3))

    if is_main_process():
        logger.info(
            'Training schedule | specialization_start_step=%d routing_anneal_steps=%d '
            'temp=[%.2f→%.2f] noise=[%.2f→0.00] grad_accum_steps=%d',
            specialization_start_step, routing_anneal_steps,
            routing_temp_start, routing_temp_end, noise_std_init, grad_accum_steps,
        )

    train_dataset, train_loader = build_train_loader(cfg, distributed, world_size, rank)
    val_loaders: dict[str, DataLoader] = {}
    if not distributed or val_distributed or is_main_process():
        for task in cfg['data'].get('task_list', list(ALL_TASKS)):
            val_loaders[task] = build_val_loader_for_task(cfg, task, distributed, val_distributed)

    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise RuntimeError('Train loader empty. Check dataset / batch size.')

    optim_steps_per_epoch = max(steps_per_epoch // grad_accum_steps, 1)
    total_steps = train_cfg['epochs'] * optim_steps_per_epoch
    warmup_steps = train_cfg['warmup_epochs'] * optim_steps_per_epoch
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Detected call of `lr_scheduler.step')
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, warmup_iters=warmup_steps, total_iters=total_steps,
        )
    scaler = GradScaler('cuda', enabled=train_cfg['amp'] and device.type == 'cuda')

    if is_main_process():
        logger.info(
            'Data | train_split=%s (%d samples) | val_loaders=%s',
            _resolve_role_split(cfg, 'train'),
            len(train_dataset),
            {t: len(v.dataset) for t, v in val_loaders.items()},
        )

    start_epoch = 0
    global_step = 0

    if args.resume and args.load_weights:
        raise ValueError('--resume and --load_weights are mutually exclusive.')

    model_to_load = model.module if distributed else model
    resume_ema_sd: dict | None = None
    if args.load_weights:
        ckpt = torch.load(args.load_weights, map_location=device, weights_only=True)
        sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        model_to_load.load_state_dict(sd)
        logger.info('Loaded pretrained weights from %s', args.load_weights)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model_to_load.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = int(ckpt.get('epoch', 0))
        global_step = int(ckpt.get('global_step', start_epoch * steps_per_epoch))
        resume_ema_sd = ckpt.get('model_ema')
        logger.info(
            'Resumed from %s | start_epoch=%d global_step=%d',
            args.resume, start_epoch, global_step,
        )

    ema_decay = float(train_cfg.get('ema_decay', 0.0))
    ema: ModelEMA | None = None
    if ema_decay > 0:
        ema = ModelEMA(model_to_load, decay=ema_decay)
        if args.resume:
            if resume_ema_sd is not None:
                missing = ema.load(resume_ema_sd)
                if missing:
                    raise RuntimeError(
                        f'EMA resume mismatch: {len(missing)} shadow keys missing from '
                        f'checkpoint model_ema (e.g. {missing[:3]}). Refusing silent partial load.'
                    )
                logger.info('EMA shadow restored from checkpoint (decay=%.4f).', ema_decay)
            else:
                logger.warning(
                    'Resume checkpoint has no model_ema — EMA shadow re-initialized '
                    'from current weights (decay=%.4f).', ema_decay,
                )
        elif is_main_process():
            logger.info('Weight EMA enabled (decay=%.4f).', ema_decay)

    writer = None
    if is_main_process():
        from torch.utils.tensorboard import SummaryWriter
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(log_dir))

    val_metric_names = [m.lower() for m in train_cfg.get('val_metrics', ['psnr', 'ssim', 'fps'])]

    for epoch in range(start_epoch, train_cfg['epochs']):
        model.train()
        sampler = train_loader.sampler
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)

        loss_meters: dict[str, AverageMeter] = {
            k: AverageMeter() for k in ('total', 'pixel', 'grad', 'perc')
        }
        metric_meters = {k: AverageMeter() for k in ('psnr', 'ssim', 'data_time', 'iter_time')}

        iterator = enumerate(train_loader, start=1)
        if is_main_process():
            iterator = tqdm(
                iterator, total=steps_per_epoch,
                desc=f'Epoch [{epoch + 1}/{train_cfg["epochs"]}]',
                leave=False,
            )

        end_time = time.perf_counter()
        accum_idx = 0
        cur_temp = routing_temp_end if routing_anneal_steps == 0 else routing_temp_start
        cur_noise = noise_std_init
        for step, batch in iterator:
            data_time = time.perf_counter() - end_time
            metric_meters['data_time'].update(data_time)
            step_start = time.perf_counter()

            if accum_idx == 0:
                criterion.specialization_enabled = global_step >= specialization_start_step

                if routing_anneal_steps > 0:
                    r = min(global_step / float(routing_anneal_steps), 1.0)
                    cur_temp = routing_temp_start + (routing_temp_end - routing_temp_start) * r
                    cur_noise = noise_std_init * (1.0 - r)
                    unwrap_model.set_routing_temperature(cur_temp)
                    unwrap_model.set_routing_noise_std(cur_noise)
                optimizer.zero_grad(set_to_none=True)

            degraded = batch['degraded_frames'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)
            coarse = batch['coarse_frames'].to(device, non_blocking=True)
            coarse_gt = batch['coarse_gt'].to(device, non_blocking=True)
            crop_box = batch['crop_box']

            with torch.amp.autocast('cuda', enabled=train_cfg['amp'] and device.type == 'cuda'):
                output = model(degraded, coarse_frames=coarse, crop_box=crop_box)
                losses = criterion(
                    output, gt, gt_coarse=coarse_gt, coarse_frames=coarse,
                    degraded_center=degraded[:, degraded.shape[1] // 2],
                )
                total_loss = losses['total'] / grad_accum_steps

            scaler.scale(total_loss).backward()
            accum_idx += 1

            if accum_idx >= grad_accum_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), train_cfg['grad_clip_max_norm'],
                )
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                if ema is not None and scaler.get_scale() >= scale_before:
                    ema.update(unwrap_model)
                global_step += 1
                accum_idx = 0

            reduced = reduce_tensor_dict(
                {k: v.detach() for k, v in losses.items()}, average=True,
            )
            batch_metric_sums = _compute_batch_metrics(
                output['output'].detach(), gt, device,
            )
            gbs = degraded.shape[0] * world_size
            batch_psnr = batch_metric_sums['psnr'] / max(gbs, 1)
            batch_ssim = batch_metric_sums['ssim'] / max(gbs, 1)

            for k, v in reduced.items():
                if k not in loss_meters:
                    loss_meters[k] = AverageMeter()
                loss_meters[k].update(v.item(), n=gbs)

            metric_meters['psnr'].update(batch_psnr, n=gbs)
            metric_meters['ssim'].update(batch_ssim, n=gbs)

            iter_time = time.perf_counter() - step_start
            metric_meters['iter_time'].update(iter_time)
            end_time = time.perf_counter()

            if is_main_process():
                iterator.set_postfix(
                    step=step, gs=global_step,
                    lr=f'{optimizer.param_groups[0]["lr"]:.2e}',
                    loss=f'{loss_meters["total"].avg:.4f}',
                    psnr=f'{metric_meters["psnr"].avg:.2f}',
                    ssim=f'{metric_meters["ssim"].avg:.4f}',
                )

            should_log_now = step % train_cfg['log_every_steps'] == 0 or step == steps_per_epoch
            if is_main_process() and should_log_now:
                lr = optimizer.param_groups[0]['lr']

                def _aux(k: str) -> float:
                    m = loss_meters.get(k)
                    return m.avg if m is not None and m.count > 0 else 0.0

                logger.info(
                    '[Epoch %d/%d][Iter %d/%d][Step %d] '
                    'Loss=%.4f PSNR=%.2f SSIM=%.4f LR=%.6f '
                    '(pix=%.3f grad=%.3f coarse=%.3f perc=%.3f inc=%.4f alpha_t=%.4f '
                    'coarse_t=%.4f ent=%.3f bal=%.4f noise=%.2f data=%.3fs iter=%.3fs)',
                    epoch + 1, train_cfg['epochs'], step, steps_per_epoch, global_step,
                    loss_meters['total'].avg, metric_meters['psnr'].avg,
                    metric_meters['ssim'].avg, lr,
                    loss_meters['pixel'].avg, _aux('grad'), _aux('coarse'),
                    loss_meters['perc'].avg,
                    _aux('incoherence'), _aux('alpha_temporal'), _aux('coarse_temporal'),
                    _aux('routing_entropy'), _aux('balance'), cur_noise,
                    metric_meters['data_time'].avg, metric_meters['iter_time'].avg,
                )
                if writer is not None:
                    for k, meter in loss_meters.items():
                        writer.add_scalar(f'train/loss_{k}', meter.avg, global_step)
                    writer.add_scalar('train/psnr', metric_meters['psnr'].avg, global_step)
                    writer.add_scalar('train/ssim', metric_meters['ssim'].avg, global_step)
                    writer.add_scalar('train/lr', lr, global_step)
                    if routing_anneal_steps > 0:
                        writer.add_scalar('train/routing_temperature', cur_temp, global_step)
                        writer.add_scalar('train/routing_noise_std', cur_noise, global_step)
                        writer.add_scalar(
                            'train/routing_noise_eff', cur_noise / max(cur_temp, 1e-6), global_step,
                        )
                for meter in list(loss_meters.values()) + list(metric_meters.values()):
                    meter.reset()

        should_validate = (epoch + 1) % train_cfg['val_every_epochs'] == 0
        if should_validate and val_loaders:
            model.eval()
            per_task_results: dict[str, dict] = {}
            eval_ctx = ema.swap(unwrap_model) if ema is not None else nullcontext()
            with eval_ctx:
                for task, vl in val_loaders.items():
                    per_task_results[task] = evaluate_allinone_model(
                        model=model, data_loader=vl, device=device,
                        metric_names=val_metric_names,
                        task_name=task,
                        distributed=distributed and val_distributed,
                        save_dir=None,
                        show_progress=is_main_process(),
                        description=f'Val Epoch {epoch + 1}',
                        amp_inference=True,
                        gpu_metrics=True,
                        tile_cfg=cfg.get('eval', {}).get('tile'),
                        flow_dir=cfg['data'].get('flow_dir'),
                    )

            if is_main_process():
                psnrs = [r.get('psnr') for r in per_task_results.values() if r.get('psnr') is not None]
                ssims = [r.get('ssim') for r in per_task_results.values() if r.get('ssim') is not None]
                mean_psnr = sum(psnrs) / len(psnrs) if psnrs else float('-inf')
                mean_ssim = sum(ssims) / len(ssims) if ssims else 0.0
                for task, r in per_task_results.items():
                    logger.info('[Val][Epoch %d] %s', epoch + 1, _format_val_log(task, r))
                    if writer is not None:
                        for k, v in r.items():
                            if isinstance(v, (int, float)) and k != 'total_frames':
                                writer.add_scalar(f'val/{task}/{k}', v, global_step)
                logger.info(
                    '[Val][Epoch %d][MEAN] PSNR=%.4f SSIM=%.6f',
                    epoch + 1, mean_psnr, mean_ssim,
                )
                if writer is not None:
                    writer.add_scalar('val/mean/psnr', mean_psnr, global_step)
                    writer.add_scalar('val/mean/ssim', mean_ssim, global_step)
            if distributed:
                dist.barrier()
            model.train()

        should_save = (epoch + 1) % train_cfg['save_every_epochs'] == 0
        if is_main_process() and should_save:
            model_to_save = model.module if distributed else model
            ckpt_payload = {
                'model': model_to_save.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'scaler': scaler.state_dict(),
                'epoch': epoch + 1,
                'global_step': global_step,
                'config': cfg,
                'model_name': MODEL_NAME,
            }
            if ema is not None:
                ckpt_payload['model_ema'] = ema.ema_state_dict(model_to_save)
            torch.save(ckpt_payload, ckpt_dir / f'epoch_{epoch + 1:04d}.pth')
            logger.info('Checkpoint saved → %s', ckpt_dir / f'epoch_{epoch + 1:04d}.pth')

    if is_main_process():
        model_to_save = model.module if distributed else model
        ckpt_payload = {
            'model': model_to_save.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'epoch': train_cfg['epochs'],
            'global_step': global_step,
            'config': cfg,
            'model_name': MODEL_NAME,
        }
        if ema is not None:
            ckpt_payload['model_ema'] = ema.ema_state_dict(model_to_save)
        torch.save(ckpt_payload, ckpt_dir / 'last.pth')
        logger.info('Last checkpoint → %s', ckpt_dir / 'last.pth')
        logger.info('Training finished | global_step=%d', global_step)

    if writer is not None:
        writer.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    parsed = parse_args()
    cfg = load_config(parsed.config)
    train(cfg, parsed)
