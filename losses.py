"""Training loss of MoCRA and the DINOv2 perceptual feature extractor.

    L = L_pix + grad_weight * L_grad + coarse_weight * L_coarse
        + perc_weight * L_perc + balance_weight * L_bal
        + 1_{step >= specialization_start} (incoherence_weight * L_inc
            + alpha_temporal_weight * L_talpha + coarse_temporal_weight * L_tY)

L_pix    : degradation-evidence weighted Charbonnier between the refiner output and GT
L_grad   : the same weighted Charbonnier on Sobel gradient magnitudes
L_coarse : Charbonnier between the center-frame coarse output and the coarse GT
L_perc   : multi-layer DINOv2 ViT-S/14 L1 (blocks 2, 5, 8, 11)
L_bal    : load-balancing KL between the atoms' marginal usage and the uniform prior
L_inc    : mean of the largest pairwise coherence values of the atom output factors
L_talpha : squared temporal difference of the routing tensor
L_tY     : temporal difference of the per-frame coarse output, gated by input motion
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mocra.refiner import sobel_magnitude
from models.mocra.routing import compute_load_balance_loss, compute_routing_entropy


_PROJECT_ROOT = Path(__file__).resolve().parent
_DINOV2_WEIGHTS_DEFAULT = _PROJECT_ROOT / 'pretrained' / 'dinov2_vits14_pretrain.pth'
_DINOV2_HUB_DIR_DEFAULT = _PROJECT_ROOT / 'pretrained' / 'facebookresearch_dinov2_main'


class DINOv2FeatureExtractor(nn.Module):
    """Multi-layer features of a frozen DINOv2 ViT-S/14.

    Features are taken from transformer blocks 2, 5, 8 and 11. The architecture
    comes from a local clone of the repository (``hub_dir`` with hubconf.py)
    when present, otherwise from ``torch.hub``. Weights are always read from
    ``weights_path``.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        hub_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        weights_path = Path(weights_path) if weights_path else _DINOV2_WEIGHTS_DEFAULT
        hub_dir = Path(hub_dir) if hub_dir else _DINOV2_HUB_DIR_DEFAULT

        if not weights_path.exists():
            raise FileNotFoundError(
                f'DINOv2 weights not found at {weights_path}. Place '
                f'dinov2_vits14_pretrain.pth under {weights_path.parent} or pass weights_path.'
            )

        self.model = self._load_dinov2_arch(hub_dir)
        state_dict = torch.load(str(weights_path), map_location='cpu', weights_only=True)
        self.model.load_state_dict(state_dict)
        for p in self.model.parameters():
            p.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _load_dinov2_arch(hub_dir: Path) -> nn.Module:
        if hub_dir.exists() and (hub_dir / 'hubconf.py').exists():
            return torch.hub.load(str(hub_dir), 'dinov2_vits14', pretrained=False, source='local')
        return torch.hub.load(
            'facebookresearch/dinov2', 'dinov2_vits14',
            pretrained=False, source='github', trust_repo=True,
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Features of an image batch x [B, 3, H, W] in [0, 1]; four maps of [B, 384, H', W']."""
        x = (x - self.mean) / self.std
        _, _, H, W = x.shape
        new_H = (H // 14) * 14
        new_W = (W // 14) * 14
        if new_H != H or new_W != W:
            x = F.interpolate(x, size=(new_H, new_W), mode='bilinear', align_corners=False)
        features = self.model.get_intermediate_layers(x, n=[2, 5, 8, 11], reshape=True)
        return list(features)


def charbonnier_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    eps: float = 1e-3,
    reduction: str = 'mean',
) -> torch.Tensor:
    """Charbonnier loss; reduction is 'mean' or 'none'."""
    loss = torch.sqrt((pred - gt) ** 2 + eps ** 2)
    return loss.mean() if reduction == 'mean' else loss


def perceptual_loss(
    feat_extractor: DINOv2FeatureExtractor,
    pred: torch.Tensor,
    gt: torch.Tensor,
) -> torch.Tensor:
    """L1 distance between DINOv2 features, averaged over the four layers."""
    pred_feats = feat_extractor(pred)
    gt_feats = feat_extractor(gt)
    loss = torch.tensor(0.0, device=pred.device)
    for pf, gf in zip(pred_feats, gt_feats):
        loss = loss + F.l1_loss(pf, gf)
    return loss / len(pred_feats)


class AllInOneLoss(nn.Module):
    """Combined training loss (Eq. 7 of the paper).

    Defaults are the paper configuration. ``specialization_enabled`` gates the
    three specialization terms; ``train.py`` clears it before
    ``specialization_start_step``.

    Args:
        pixel_weight: weight of the Charbonnier pixel term.
        grad_weight: weight of the Sobel gradient term.
        coarse_weight: weight of the coarse-branch term.
        perc_weight: weight of the DINOv2 perceptual term (0 skips DINOv2).
        balance_weight: weight of the load-balancing term.
        incoherence_weight: weight of the atom incoherence term.
        alpha_temporal_weight: weight of the routing temporal term.
        coarse_temporal_weight: weight of the coarse temporal term.
        charbonnier_eps: Charbonnier epsilon.
        dew_lambda: lambda of the degradation-evidence weighting map (0 disables it).
        dew_scale: s of the weighting map.
        dew_highpass_kernel: box size of the high-pass residual filter.
        dew_smooth_kernel: box size of the evidence smoothing filter.
        coarse_temporal_rho: rho of the static-region gate of the coarse temporal term.
        incoherence_top_pairs: number of largest pairwise cosine values per site.
        dinov2_weights_path: path to the DINOv2 ViT-S/14 weights.
        dinov2_hub_dir: local clone of the DINOv2 repository.
    """

    def __init__(
        self,
        pixel_weight: float = 1.0,
        grad_weight: float = 0.15,
        coarse_weight: float = 0.8,
        perc_weight: float = 0.025,
        balance_weight: float = 0.01,
        incoherence_weight: float = 0.03,
        alpha_temporal_weight: float = 0.08,
        coarse_temporal_weight: float = 0.02,
        charbonnier_eps: float = 1e-3,
        dew_lambda: float = 24.0,
        dew_scale: float = 0.03,
        dew_highpass_kernel: int = 17,
        dew_smooth_kernel: int = 3,
        coarse_temporal_rho: float = 0.05,
        incoherence_top_pairs: int = 10,
        dinov2_weights_path: str | Path | None = None,
        dinov2_hub_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.pixel_weight = pixel_weight
        self.grad_weight = grad_weight
        self.coarse_weight = coarse_weight
        self.perc_weight = perc_weight
        self.balance_weight = balance_weight
        self.incoherence_weight = incoherence_weight
        self.alpha_temporal_weight = alpha_temporal_weight
        self.coarse_temporal_weight = coarse_temporal_weight
        self.charbonnier_eps = charbonnier_eps
        self.dew_lambda = dew_lambda
        self.dew_scale = dew_scale
        self.dew_highpass_kernel = dew_highpass_kernel
        self.dew_smooth_kernel = dew_smooth_kernel
        self.coarse_temporal_rho = coarse_temporal_rho
        self.incoherence_top_pairs = incoherence_top_pairs
        self.specialization_enabled = True

        self.feat_extractor: nn.Module | None = None
        if perc_weight > 0:
            self.feat_extractor = DINOv2FeatureExtractor(
                weights_path=dinov2_weights_path,
                hub_dir=dinov2_hub_dir,
            )

    def _dew_weight_map(
        self, degraded_center: torch.Tensor, gt: torch.Tensor,
    ) -> torch.Tensor:
        """Detached FP32 weighting map: M = D^2 / (D^2 + s^2), w = (1 + lambda M) / mean(w)."""
        device_type = degraded_center.device.type
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
            residual = degraded_center.float() - gt.float()
            kernel = self.dew_highpass_kernel
            low_pass = F.avg_pool2d(
                residual, kernel, stride=1, padding=kernel // 2, count_include_pad=False,
            )
            evidence = (residual - low_pass).abs().mean(dim=1, keepdim=True)
            smooth_kernel = self.dew_smooth_kernel
            if smooth_kernel > 1:
                evidence = F.avg_pool2d(
                    evidence, smooth_kernel, stride=1, padding=smooth_kernel // 2,
                    count_include_pad=False,
                )
            m = evidence.square() / (evidence.square() + self.dew_scale ** 2)
            w = 1.0 + self.dew_lambda * m
            w = w / w.mean(dim=(1, 2, 3), keepdim=True)
        return w.detach()

    def _specialized_weight(self, weight: float) -> float:
        return weight if self.specialization_enabled else 0.0

    def forward(
        self,
        model_output: dict[str, torch.Tensor],
        gt: torch.Tensor,
        gt_coarse: torch.Tensor | None = None,
        coarse_frames: torch.Tensor | None = None,
        degraded_center: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the loss terms and their weighted total.

        Args:
            model_output: dict with 'output' [B, 3, H, W]; MoCRA also provides
                'output_coarse' [B, 3, gh, gw], 'output_coarse_all' [B, T, 3, gh, gw]
                (training only), 'alpha' [B, T, L, K] and 'atom_pool'.
            gt: [B, 3, H, W] ground truth at the native crop.
            gt_coarse: [B, 3, gh, gw] ground truth of the coarse view.
            coarse_frames: [B, T, 3, gh, gw] degraded coarse view of the window; it
                gives the static-region gate of the coarse temporal term.
            degraded_center: [B, 3, H, W] degraded center-frame crop aligned with
                gt; required when dew_lambda > 0.
        Returns:
            dict with 'total' and the individual terms.
        """
        pred = model_output['output']
        losses: dict[str, torch.Tensor] = {}

        dew_w: torch.Tensor | None = None
        if self.dew_lambda > 0:
            if degraded_center is None:
                raise ValueError(
                    'dew_lambda > 0 requires degraded_center (the degraded center-frame '
                    'crop aligned with gt).'
                )
            dew_w = self._dew_weight_map(degraded_center, gt)

        if dew_w is None:
            losses['pixel'] = charbonnier_loss(pred, gt, self.charbonnier_eps)
            losses['grad'] = charbonnier_loss(
                sobel_magnitude(pred), sobel_magnitude(gt), self.charbonnier_eps,
            )
        else:
            pix_map = charbonnier_loss(pred, gt, self.charbonnier_eps, reduction='none')
            losses['pixel'] = (pix_map * dew_w).mean()
            grad_map = charbonnier_loss(
                sobel_magnitude(pred), sobel_magnitude(gt),
                self.charbonnier_eps, reduction='none',
            )
            losses['grad'] = (grad_map * dew_w).mean()

        if self.feat_extractor is not None:
            losses['perc'] = perceptual_loss(self.feat_extractor, pred, gt)
        else:
            losses['perc'] = torch.tensor(0.0, device=pred.device)

        total = self.pixel_weight * losses['pixel'] + self.perc_weight * losses['perc']
        if self.grad_weight > 0:
            total = total + self.grad_weight * losses['grad']

        output_coarse = model_output.get('output_coarse')
        if output_coarse is not None and gt_coarse is not None:
            losses['coarse'] = charbonnier_loss(output_coarse, gt_coarse, self.charbonnier_eps)
            if self.coarse_weight > 0:
                total = total + self.coarse_weight * losses['coarse']

        alpha = model_output.get('alpha')
        atom_pool = model_output.get('atom_pool')
        output_coarse_all = model_output.get('output_coarse_all')

        if alpha is not None and alpha.shape[1] > 1:
            diff = alpha[:, 1:] - alpha[:, :-1]
            losses['alpha_temporal'] = (diff ** 2).mean()
            w = self._specialized_weight(self.alpha_temporal_weight)
            if w > 0:
                total = total + w * losses['alpha_temporal']

        if alpha is not None:
            losses['routing_entropy'] = compute_routing_entropy(alpha)
            losses['balance'] = compute_load_balance_loss(alpha)
            if self.balance_weight > 0:
                total = total + self.balance_weight * losses['balance']

        if atom_pool is not None and hasattr(atom_pool, 'top_coherence'):
            cohs = []
            for l in range(atom_pool.num_layers):
                top_vals = atom_pool.top_coherence(l, self.incoherence_top_pairs)
                if top_vals.numel() > 0:
                    cohs.append(top_vals.mean())
            if cohs:
                losses['incoherence'] = torch.stack(cohs).mean()
                w = self._specialized_weight(self.incoherence_weight)
                if w > 0:
                    total = total + w * losses['incoherence']

        if output_coarse_all is not None and output_coarse_all.shape[1] > 1:
            diff = (output_coarse_all[:, 1:] - output_coarse_all[:, :-1]).abs()
            if coarse_frames is not None and coarse_frames.shape[:2] == output_coarse_all.shape[:2]:
                with torch.no_grad():
                    in_diff = (coarse_frames[:, 1:] - coarse_frames[:, :-1]).abs().mean(dim=2)
                    B, Tm1 = in_diff.shape[:2]
                    in_diff = F.avg_pool2d(
                        in_diff.reshape(B * Tm1, 1, *in_diff.shape[-2:]),
                        kernel_size=7, stride=1, padding=3,
                    ).reshape(B, Tm1, 1, *in_diff.shape[-2:])
                    static_mask = torch.exp(-in_diff / self.coarse_temporal_rho)
                losses['coarse_temporal'] = (diff * static_mask).mean()
            else:
                losses['coarse_temporal'] = diff.mean()
            w = self._specialized_weight(self.coarse_temporal_weight)
            if w > 0:
                total = total + w * losses['coarse_temporal']

        losses['total'] = total
        return losses


__all__ = [
    'AllInOneLoss',
    'DINOv2FeatureExtractor',
    'charbonnier_loss',
    'perceptual_loss',
]
