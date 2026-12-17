"""Coarse-branch backbone.

Each block pairs channel attention with a gated depthwise feed-forward network
(Restormer-style) and couples the window with a depthwise convolution along the
frame axis. The four linear projections of a block (qkv, proj, fc1, fc2) are
injection sites. A Temporal Consensus Readout fuses the window into the
center-frame latent.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .atom import MoCRAAdapter


class ChannelAttention(nn.Module):
    """Multi-head attention along the channel axis, linear in the spatial area.

    Injection sites: ``qkv`` (dim -> 3*dim) and ``proj`` (dim -> dim).
    """

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim {dim} must be divisible by num_heads {num_heads}')
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        adapter_qkv: MoCRAAdapter | None = None,
        adapter_proj: MoCRAAdapter | None = None,
        alpha_qkv: torch.Tensor | None = None,
        alpha_proj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, C, H, W = x.shape
        x_seq = x.permute(0, 2, 3, 1).reshape(N, H * W, C)

        qkv = adapter_qkv(x_seq, alpha_qkv) if adapter_qkv is not None else self.qkv(x_seq)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.transpose(1, 2).reshape(N, self.num_heads, C // self.num_heads, H * W)
        k = k.transpose(1, 2).reshape(N, self.num_heads, C // self.num_heads, H * W)
        v = v.transpose(1, 2).reshape(N, self.num_heads, C // self.num_heads, H * W)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.reshape(N, C, H * W).transpose(1, 2)

        out = adapter_proj(out, alpha_proj) if adapter_proj is not None else self.proj(out)
        return out.transpose(1, 2).reshape(N, C, H, W)


class GatedFFN(nn.Module):
    """Gated depthwise feed-forward network: fc1 -> DWConv -> GELU gate -> fc2.

    Injection sites: ``fc1`` (dim -> 2*hidden) and ``fc2`` (hidden -> dim).
    """

    def __init__(self, dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.hidden = hidden
        self.fc1 = nn.Linear(dim, hidden * 2, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        adapter_fc1: MoCRAAdapter | None = None,
        adapter_fc2: MoCRAAdapter | None = None,
        alpha_fc1: torch.Tensor | None = None,
        alpha_fc2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, C, H, W = x.shape
        x_seq = x.permute(0, 2, 3, 1).reshape(N, H * W, C)
        x_seq = adapter_fc1(x_seq, alpha_fc1) if adapter_fc1 is not None else self.fc1(x_seq)
        x_map = x_seq.transpose(1, 2).reshape(N, self.hidden * 2, H, W)
        x_map = self.dwconv(x_map)
        a, b = x_map.chunk(2, dim=1)
        x_map = F.gelu(a) * b
        x_seq = x_map.flatten(2).transpose(1, 2)
        x_seq = adapter_fc2(x_seq, alpha_fc2) if adapter_fc2 is not None else self.fc2(x_seq)
        return x_seq.transpose(1, 2).reshape(N, C, H, W)


class TemporalMix(nn.Module):
    """Residual depthwise convolution along the frame axis (kernel 3, one filter per channel)."""

    def __init__(self, dim: int, num_frames: int) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BT, C, H, W = x.shape
        T = self.num_frames
        if BT % T != 0:
            raise RuntimeError(f'TemporalMix expects leading dim divisible by num_frames={T}, got {BT}')
        B = BT // T

        x5 = x.view(B, T, C, H, W)
        w = self.conv.weight.view(C, 3)
        w_prev = w[:, 0].view(1, 1, C, 1, 1)
        w_self = w[:, 1].view(1, 1, C, 1, 1)
        w_next = w[:, 2].view(1, 1, C, 1, 1)
        bias = self.conv.bias.view(1, 1, C, 1, 1)
        mix = x5 * w_self + bias
        mix[:, 1:] = mix[:, 1:] + x5[:, :-1] * w_prev
        mix[:, :-1] = mix[:, :-1] + x5[:, 1:] * w_next
        return x + mix.reshape(BT, C, H, W)


class RestormerLiteBlock(nn.Module):
    """x <- x + attn(norm(x)); x <- x + ffn(norm(x)); x <- temporal_mix(x)."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, num_frames: int = 5) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=1, num_channels=dim)
        self.attn = ChannelAttention(dim, num_heads=num_heads)
        self.norm2 = nn.GroupNorm(num_groups=1, num_channels=dim)
        self.ffn = GatedFFN(dim, mlp_ratio=mlp_ratio)
        self.temporal_mix = TemporalMix(dim, num_frames=num_frames)

    def injection_dims(self) -> list[tuple[int, int]]:
        return [
            (self.attn.qkv.in_features, self.attn.qkv.out_features),
            (self.attn.proj.in_features, self.attn.proj.out_features),
            (self.ffn.fc1.in_features, self.ffn.fc1.out_features),
            (self.ffn.fc2.in_features, self.ffn.fc2.out_features),
        ]

    def forward(
        self,
        x: torch.Tensor,
        adapters: tuple[MoCRAAdapter, MoCRAAdapter, MoCRAAdapter, MoCRAAdapter],
        alphas: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        a_qkv, a_proj, a_fc1, a_fc2 = adapters
        al_qkv, al_proj, al_fc1, al_fc2 = alphas
        x = x + self.attn(self.norm1(x), a_qkv, a_proj, al_qkv, al_proj)
        x = x + self.ffn(self.norm2(x), a_fc1, a_fc2, al_fc1, al_fc2)
        x = self.temporal_mix(x)
        return x


class TemporalConsensusReadout(nn.Module):
    """Fuse the window into the center frame with a per-position softmax over frames.

    Scores come from a zero-initialized 3x3 convolution; the center frame
    receives ``center_bias`` before the softmax. Static regions average over
    the window while moving regions follow the center frame.
    """

    def __init__(self, dim: int, num_frames: int, center_bias: float = 2.0) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.center_bias = center_bias
        self.score_conv = nn.Conv2d(dim, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.score_conv.weight)
        nn.init.zeros_(self.score_conv.bias)

    def forward(self, x_bt: torch.Tensor) -> torch.Tensor:
        BT, C, H, W = x_bt.shape
        T = self.num_frames
        B = BT // T
        x = x_bt.view(B, T, C, H, W)
        s = self.score_conv(x_bt).view(B, T, 1, H, W)
        bias = torch.zeros(T, device=s.device, dtype=s.dtype)
        bias[T // 2] = self.center_bias
        s = s + bias.view(1, T, 1, 1, 1)
        w = s.softmax(dim=1)
        return (x * w).sum(dim=1)


class MoCRABackbone(nn.Module):
    """Stack of blocks with rank-1 injection and a center-frame readout.

    Each block exposes four injection sites, so the backbone has
    ``num_blocks * 4`` sites; site ``block_idx * 4 + slot`` maps to the same
    index of the atom pool.
    """

    def __init__(
        self,
        dim: int,
        num_blocks: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        num_frames: int = 5,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_blocks = num_blocks
        self.num_frames = num_frames
        self.adapters_per_block = 4
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            RestormerLiteBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, num_frames=num_frames)
            for _ in range(num_blocks)
        ])
        self.readout = TemporalConsensusReadout(dim, num_frames=num_frames)

    def injection_dims(self) -> list[tuple[int, int]]:
        """(d_in, d_out) of every backbone injection site, in site order."""
        dims: list[tuple[int, int]] = []
        for block in self.blocks:
            dims.extend(block.injection_dims())
        return dims

    def forward(
        self,
        x: torch.Tensor,
        adapters: list[MoCRAAdapter],
        alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the backbone.

        Args:
            x: [B*T, C, H, W] per-frame latents.
            adapters: one adapter per backbone site.
            alpha: [B, T, L, K] routing weights of the backbone sites.
        Returns:
            x_bt: [B*T, C, H, W] per-frame latents.
            x_center: [B, C, H, W] center-frame latent after the readout.
        """
        B, T, L, _ = alpha.shape
        BT = B * T
        if x.shape[0] != BT:
            raise ValueError(f'x leading dim {x.shape[0]} != B*T={BT}')
        if len(adapters) != L:
            raise ValueError(f'expected {L} adapters, got {len(adapters)}')

        alpha_flat = alpha.reshape(BT, L, -1)
        for b_idx, block in enumerate(self.blocks):
            slot = b_idx * self.adapters_per_block
            adps = (adapters[slot], adapters[slot + 1], adapters[slot + 2], adapters[slot + 3])
            alphas = (
                alpha_flat[:, slot],
                alpha_flat[:, slot + 1],
                alpha_flat[:, slot + 2],
                alpha_flat[:, slot + 3],
            )
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, adps, alphas, use_reentrant=False)
            else:
                x = block(x, adps, alphas)

        return x, self.readout(x)


__all__ = [
    'ChannelAttention',
    'GatedFFN',
    'TemporalMix',
    'RestormerLiteBlock',
    'TemporalConsensusReadout',
    'MoCRABackbone',
]
