"""Sparse top-r routing and routing regularizers.

Temperature-scaled top-r selection with Gaussian exploration noise during
training, following the sparsely gated mixture of Shazeer et al. (2017).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


def noisy_topk_softmax(
    logits: torch.Tensor,
    topk: int,
    temperature: float = 1.0,
    noise_std: float = 0.0,
    training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse routing weights from raw logits.

    Args:
        logits: [..., K] routing logits.
        topk: number of active atoms r.
        temperature: softmax temperature.
        noise_std: std of the Gaussian exploration noise (training only).
        training: add noise when True.
    Returns:
        alpha: [..., K] weights that sum to one over the top-r entries and are zero elsewhere.
        topk_idx: [..., r] indices of the active atoms.
    """
    if training and noise_std > 0:
        logits = logits + torch.randn_like(logits) * noise_std

    scaled = logits / max(temperature, 1e-6)
    k = min(topk, scaled.shape[-1])
    topk_val, topk_idx = torch.topk(scaled, k=k, dim=-1)
    topk_weights = F.softmax(topk_val, dim=-1)

    alpha = torch.zeros_like(logits, dtype=topk_weights.dtype)
    alpha.scatter_(-1, topk_idx, topk_weights)
    return alpha, topk_idx


def compute_routing_entropy(alpha: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Mean entropy of the routing distributions, logged as a diagnostic."""
    p = alpha.clamp_min(eps)
    return -(p * p.log()).sum(dim=-1).mean()


def compute_load_balance_loss(alpha: torch.Tensor) -> torch.Tensor:
    """KL divergence from the uniform distribution to the global atom-usage marginal.

    This direction penalizes dead atoms without bound. Under DDP the marginal is
    averaged across ranks (straight-through, so each rank keeps the gradient of
    its local mean); every rank must call this function in the same order.
    """
    K = alpha.shape[-1]
    mean_alpha = alpha.reshape(-1, K).float().mean(dim=0)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        global_mean = mean_alpha.detach().clone()
        dist.all_reduce(global_mean, op=dist.ReduceOp.SUM)
        global_mean /= dist.get_world_size()
        mean_alpha = mean_alpha + (global_mean - mean_alpha.detach())
    mean_alpha = mean_alpha.clamp_min(1e-9)
    uniform = torch.full_like(mean_alpha, 1.0 / K)
    return F.kl_div(mean_alpha.log(), uniform, reduction='sum')


__all__ = ['noisy_topk_softmax', 'compute_routing_entropy', 'compute_load_balance_loss']
