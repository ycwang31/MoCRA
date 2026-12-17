"""MoCRA smoke test (CPU-friendly, no DINOv2 and no dataset).

Checks:
  1. default model size (3.64M parameters, 68 injection sites) and a smoke-scale build.
  2. training forward with coarse-view crops returns the expected fields and shapes.
  3. single-resolution forward through the coarse view and the refiner.
  4. inference at the same and at a resized target.
  5. tiled inference (fallback tiling through ``force_tile``).
  6. AllInOneLoss with perc_weight=0 runs end-to-end and backward reaches the
     atom pool, adapters, composer, refiner and stem.

Run:
    python tests/test_mocra_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _section(title: str) -> None:
    print(f'\n===== {title} =====')


def main() -> None:
    torch.manual_seed(0)
    device = 'cpu'

    _section('[1] default model size and smoke-scale instantiation')
    from models import MoCRANet
    default_model = MoCRANet()
    default_params = sum(p.numel() for p in default_model.parameters()) / 1e6
    print(f'default: params={default_params:.3f}M L={default_model.num_layers}')
    assert abs(default_params - 3.64) < 0.02, f'expected ~3.64M parameters, got {default_params:.3f}M'
    assert default_model.num_bb_layers == 14 * 4
    assert default_model.num_layers == 56 + 12

    model = MoCRANet(
        num_frames=5,
        base_dim=24,
        num_blocks=2,
        num_atoms=16,
        atom_topk=4,
        unshuffle_factor=4,
        refiner_dim=8,
        refiner_layers=2,
        attn_heads=2,
        dca_short_side=64,
        bb_short_side=64,
        dca_proj_hidden=32,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f'OK | params={n_params:.3f}M trainable={n_trainable:.3f}M L={model.num_layers}')
    assert n_trainable == n_params, 'all model parameters should be trainable'
    assert model.num_bb_layers == 2 * 4, f'expected L_bb=8, got {model.num_bb_layers}'
    assert model.num_layers == 2 * 4 + 2 * 2, f'expected L=12, got {model.num_layers}'

    _section('[2] training forward with a coarse view and a native crop')
    model.train()
    x = torch.randn(1, 5, 3, 64, 64, device=device)
    gt = torch.rand(1, 3, 64, 64, device=device)
    coarse = torch.randn(1, 5, 3, 64, 64, device=device)
    crop = x[:, :, :, :32, :32]
    crop_box = torch.tensor([[0, 0, 32, 64, 64]], dtype=torch.long)
    out = model(crop, coarse_frames=coarse, crop_box=crop_box)
    print({k: tuple(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__
           for k, v in out.items() if k != 'atom_pool'})
    assert out['output'].shape == (1, 3, 32, 32)
    assert out['output_coarse'].shape == (1, 3, 64, 64)
    assert out['output_coarse_all'].shape == (1, 5, 3, 64, 64)
    assert out['alpha'].shape == (1, 5, model.num_layers, model.num_atoms)

    nnz_per_row = (out['alpha'] > 0).sum(dim=-1)
    assert (nnz_per_row <= model.atom_topk).all(), \
        f'alpha has rows with > topk nnz: max={nnz_per_row.max().item()}'

    _section('[2b] single-resolution forward')
    out_full = model(x)
    assert out_full['output'].shape == (1, 3, 64, 64)
    assert out_full['output_coarse'].shape == (1, 3, 64, 64)
    assert out_full['output_coarse_all'].shape == (1, 5, 3, 64, 64)

    _section('[3] inference same target size')
    model.eval()
    y = model.inference(x, target_h=64, target_w=64)
    assert y.shape == (1, 3, 64, 64), y.shape
    print(f'OK | y.shape={tuple(y.shape)} y.range=({y.min():.3f},{y.max():.3f})')

    _section('[4] inference with resize target')
    y2 = model.inference(x, target_h=80, target_w=96)
    assert y2.shape == (1, 3, 80, 96), y2.shape
    print(f'OK | resized y.shape={tuple(y2.shape)}')

    _section('[5] inference_tiled (tile_size=32, overlap=8, force_tile=True)')
    y3 = model.inference_tiled(
        x, target_h=64, target_w=64, tile_size=32, overlap=8, force_tile=True,
    )
    assert y3.shape == (1, 3, 64, 64), y3.shape
    assert torch.isfinite(y3).all()
    diff = (y3 - y).abs().mean().item()
    print(f'OK | tiled y.shape={tuple(y3.shape)} mean|tiled - whole|={diff:.4e}')

    _section('[6] loss backward (perc=0 to skip DINOv2)')
    from losses import AllInOneLoss
    crit = AllInOneLoss(
        pixel_weight=1.0,
        grad_weight=0.15,
        coarse_weight=0.8,
        perc_weight=0.0,
        balance_weight=0.01,
        incoherence_weight=0.1,
        alpha_temporal_weight=0.05,
        coarse_temporal_weight=0.05,
        dew_lambda=24.0,
        dew_scale=0.03,
        incoherence_top_pairs=4,
    )
    assert crit.feat_extractor is None, 'perc_weight=0 must skip DINOv2 instantiation'

    model.train()
    out = model(x)
    losses = crit(
        out, gt, gt_coarse=gt, coarse_frames=x, degraded_center=x[:, 2],
    )
    for k, v in losses.items():
        print(f'  {k}: {float(v.detach()):.4e}')
    expected_keys = {
        'pixel', 'grad', 'perc', 'coarse', 'alpha_temporal', 'routing_entropy',
        'balance', 'incoherence', 'coarse_temporal', 'total',
    }
    assert set(losses.keys()) == expected_keys, f'unexpected loss keys: {set(losses.keys()) ^ expected_keys}'

    crit.specialization_enabled = False
    gated = crit(out, gt, gt_coarse=gt, coarse_frames=x, degraded_center=x[:, 2])
    assert float(gated['total']) < float(losses['total']), 'specialization gate should drop the gated terms'
    crit.specialization_enabled = True

    losses['total'].backward()
    grad_summary = {
        'atom_pool.U[0]': model.atom_pool.U[0].grad,
        'atom_pool.V[0]': model.atom_pool.V[0].grad,
        'backbone.blocks[0].attn.qkv.weight': model.backbone.blocks[0].attn.qkv.weight.grad,
        'dca.route_head.weight': model.dca.route_head.weight.grad,
        'refiner.tail.weight': model.refiner.tail.weight.grad,
        'refiner.guidance_proj.weight': model.refiner.guidance_proj.weight.grad,
        'atom_pool.U[L_bb] (refiner site)': model.atom_pool.U[model.num_bb_layers].grad,
        'stem.weight': model.stem.weight.grad,
    }
    for name, g in grad_summary.items():
        assert g is not None, f'no gradient for {name}'
        print(f'  grad[{name}] shape={tuple(g.shape)} norm={g.norm().item():.4e}')

    print('\nALL SMOKE CHECKS PASSED ✓')


if __name__ == '__main__':
    main()
