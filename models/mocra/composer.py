"""Atom Composer: maps the reduced coarse view of a window to the routing tensor.

The composer reads the five-frame window as one stacked tensor, aggregates
spatial evidence with learnable register tokens, and emits sparse per-frame,
per-site routing weights ``alpha`` of shape ``[B, T, L, K]``. It never
predicts a degradation class.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .routing import noisy_topk_softmax


class _AttnFFNBlock(nn.Module):
    """Pre-norm multi-head self-attention and feed-forward block."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True, bias=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.norm1(x)
        a, _ = self.attn(n, n, n, need_weights=False)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


class AtomComposer(nn.Module):
    """Convolutional stem, register-token self-attention and a factorized routing head.

    Args:
        in_channels: channels of the stacked window input (T x per-frame channels).
        num_frames: T.
        num_layers: L, the number of injection sites.
        num_atoms: K, atoms per site.
        topk: r, active atoms per frame and site.
        stem_channels: width of the three-stage strided stem.
        proj_hidden: hidden width of the register-token projection.
        temperature: routing softmax temperature.
        noise_std: std of the exploration noise added to the logits during training.
        num_register_tokens: number of learnable register tokens.
        attn_layers: depth of the register-token self-attention.
        attn_heads: attention heads.
        head_dim: per-frame embedding width of the factorized routing head.
    """

    def __init__(
        self,
        in_channels: int,
        num_frames: int,
        num_layers: int,
        num_atoms: int,
        topk: int,
        stem_channels: int = 64,
        proj_hidden: int = 192,
        temperature: float = 1.0,
        noise_std: float = 0.3,
        num_register_tokens: int = 4,
        attn_layers: int = 1,
        attn_heads: int = 2,
        head_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.num_layers = num_layers
        self.num_atoms = num_atoms
        self.topk = topk
        self.head_dim = head_dim
        self.temperature = temperature
        self.noise_std = noise_std
        self.num_register_tokens = num_register_tokens

        c0 = stem_channels // 2
        c1 = stem_channels
        c2 = stem_channels * 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c0), c0),
            nn.GELU(),
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c1), c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c2), c2),
            nn.GELU(),
        )
        if c2 % attn_heads != 0:
            raise ValueError(f'attn_heads={attn_heads} must divide stem output dim {c2}')
        self.embed_dim = c2

        self.register_tokens = nn.Parameter(
            torch.randn(1, num_register_tokens, c2) * (1.0 / math.sqrt(c2)),
        )
        self.attn_blocks = nn.ModuleList([
            _AttnFFNBlock(dim=c2, num_heads=attn_heads) for _ in range(attn_layers)
        ])

        self.proj = nn.Sequential(
            nn.Linear(num_register_tokens * c2, proj_hidden),
            nn.GELU(),
        )
        self.frame_proj = nn.Linear(proj_hidden, num_frames * head_dim)
        self.route_head = nn.Linear(head_dim, num_layers * num_atoms)

    def set_temperature(self, temperature: float) -> None:
        self.temperature = float(temperature)

    def set_noise_std(self, noise_std: float) -> None:
        """Noise is added before temperature scaling, so it is annealed with the temperature."""
        self.noise_std = float(noise_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute routing weights.

        Args:
            x: [B, T*C, H, W] pixel-unshuffled frames of the window, stacked along channels.
        Returns:
            alpha: [B, T, L, K] sparse routing weights.
        """
        feat = self.stem(x)
        B, C, H, W = feat.shape
        spatial_tokens = feat.permute(0, 2, 3, 1).reshape(B, H * W, C)

        reg = self.register_tokens.expand(B, -1, -1)
        tokens = torch.cat([reg, spatial_tokens], dim=1)
        for blk in self.attn_blocks:
            tokens = blk(tokens)

        reg_out = tokens[:, : self.num_register_tokens]
        h = self.proj(reg_out.reshape(B, -1))
        per_frame = self.frame_proj(h).view(B, self.num_frames, self.head_dim)
        logits = self.route_head(per_frame)
        logits = logits.view(B, self.num_frames, self.num_layers, self.num_atoms)
        alpha, _ = noisy_topk_softmax(
            logits,
            topk=self.topk,
            temperature=self.temperature,
            noise_std=self.noise_std,
            training=self.training,
        )
        return alpha


__all__ = ['AtomComposer']
