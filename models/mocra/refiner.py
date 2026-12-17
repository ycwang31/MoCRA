"""Native-scale refiner of the fine band.

For each native window the refiner stacks the upsampled coarse output, the
degraded center frame and its Sobel magnitude, and the two adjacent frames
with their absolute differences. Pixel-unshuffle moves the stack to half
resolution, where conditioned depthwise blocks with rank-1 injection sites
predict a residual that is added to the coarse output at native resolution.
The coarse branch conditions the refiner through the atom sites, a FiLM
modulation built from the routing tensor, and a cross-scale guidance latent.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .atom import AtomPool


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])

_SOBEL_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    """Per-channel Sobel gradient magnitude."""
    C = x.shape[1]
    key = (x.device, x.dtype, C)
    cached = _SOBEL_CACHE.get(key)
    if cached is None:
        kx = _SOBEL_X.to(x.device, x.dtype).view(1, 1, 3, 3).expand(C, 1, 3, 3).contiguous()
        ky = _SOBEL_Y.to(x.device, x.dtype).view(1, 1, 3, 3).expand(C, 1, 3, 3).contiguous()
        _SOBEL_CACHE[key] = (kx, ky)
        cached = (kx, ky)
    kx, ky = cached
    gx = F.conv2d(x, kx, padding=1, groups=C)
    gy = F.conv2d(x, ky, padding=1, groups=C)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)


class MoCRAConvAdapter(nn.Module):
    """1x1 convolution with a frame-conditioned sparse rank-1 update.

    ``y = conv(x) + sum_k alpha_k * u_k (v_k^T x)`` applied per pixel. The atom
    pool is kept in a tuple so that it is registered only once, by ``MoCRANet``.
    """

    def __init__(self, base_conv: nn.Conv2d, atom_pool: AtomPool, layer_idx: int) -> None:
        super().__init__()
        if base_conv.kernel_size != (1, 1):
            raise ValueError(f'MoCRAConvAdapter requires a 1x1 conv, got {base_conv.kernel_size}')
        d_in, d_out = atom_pool.d_pairs[layer_idx]
        if base_conv.in_channels != d_in or base_conv.out_channels != d_out:
            raise ValueError(
                f'Adapter layer {layer_idx} dims mismatch: pool=({d_in},{d_out}) '
                f'conv=({base_conv.in_channels},{base_conv.out_channels})'
            )
        self.base_conv = base_conv
        self._pool_ref = (atom_pool,)
        self.layer_idx = layer_idx

    def forward(self, x: torch.Tensor, alpha_l: torch.Tensor) -> torch.Tensor:
        """Apply the adapter to ``x`` [N, d_in, H, W] with routing ``alpha_l`` [N, K]."""
        pool = self._pool_ref[0]
        y = self.base_conv(x)
        U, V = pool.get(self.layer_idx)
        topk_vals, topk_idx = torch.topk(alpha_l, k=pool.topk, dim=-1)
        V_sel = V[topk_idx]
        U_sel = U[topk_idx]
        x_proj = torch.einsum('nrc,nchw->nrhw', V_sel, x)
        x_proj = x_proj * topk_vals.unsqueeze(-1).unsqueeze(-1)
        delta = torch.einsum('nrhw,nrm->nmhw', x_proj, U_sel)
        return y + delta


class DepthwiseModBlock(nn.Module):
    """Depthwise conv and two pointwise convs with FiLM modulation; pw1/pw2 are injection sites."""

    def __init__(self, dim: int, beta_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.pw1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.pw2 = nn.Conv2d(dim, dim, kernel_size=1)
        self.mod = nn.Linear(beta_dim, 2 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(
        self,
        x: torch.Tensor,
        beta: torch.Tensor,
        adapter_pw1: MoCRAConvAdapter | None = None,
        adapter_pw2: MoCRAConvAdapter | None = None,
        alpha_pw1: torch.Tensor | None = None,
        alpha_pw2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale, shift = self.mod(beta).chunk(2, dim=-1)
        scale = (1.0 + scale).view(scale.shape[0], -1, 1, 1)
        shift = shift.view(shift.shape[0], -1, 1, 1)
        y = self.dwconv(x)
        y = adapter_pw1(y, alpha_pw1) if adapter_pw1 is not None else self.pw1(y)
        y = F.gelu(y)
        y = adapter_pw2(y, alpha_pw2) if adapter_pw2 is not None else self.pw2(y)
        return x + y * scale + shift


class HFGuidedRefiner(nn.Module):
    """Half-resolution conditioned block stack with a native-resolution tail.

    Args:
        dim: width at the half-resolution working scale.
        num_layers: number of conditioned blocks.
        num_atoms: K, atoms per site.
        num_inject_layers: total number of sites L (backbone and refiner); the
            FiLM pooling of ``alpha`` spans all of them.
        delta_alpha_dim: width of the Sobel summary of the native window.
        use_neighbor_frames: feed the adjacent frames and their absolute differences.
        large_kernel_layer_idx: block that uses a 5x5 depthwise kernel (default: middle).
        unshuffle: pixel-unshuffle factor into the working scale.
        guidance_dim: channels of the projected backbone guidance (0 disables it).
        guidance_in_dim: channels of the backbone latent.
        atom_pool: shared atom pool holding the refiner sites (None disables injection).
        site_layer_offset: index of the first refiner site in the pool.
        tail_dim: channels of the native-resolution tail.
    """

    def __init__(
        self,
        dim: int = 64,
        num_layers: int = 6,
        num_atoms: int = 96,
        num_inject_layers: int = 68,
        delta_alpha_dim: int = 32,
        use_neighbor_frames: bool = True,
        large_kernel_layer_idx: int | None = None,
        unshuffle: int = 2,
        guidance_dim: int = 32,
        guidance_in_dim: int = 64,
        atom_pool: AtomPool | None = None,
        site_layer_offset: int = 0,
        tail_dim: int = 12,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_atoms = num_atoms
        self.num_inject_layers = num_inject_layers
        self.delta_alpha_dim = delta_alpha_dim
        self.use_neighbor_frames = use_neighbor_frames
        self.unshuffle = int(unshuffle)
        self.guidance_dim = guidance_dim
        self.site_layer_offset = site_layer_offset
        self.num_atom_sites = 2 * num_layers if atom_pool is not None else 0

        in_ch = 3 + 3 + 3 + (12 if use_neighbor_frames else 0)
        self.in_channels = in_ch
        u = self.unshuffle
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch * u * u + guidance_dim, dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.guidance_proj = (
            nn.Conv2d(guidance_in_dim, guidance_dim, kernel_size=1) if guidance_dim > 0 else None
        )

        self.delta_alpha_conv = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(8, delta_alpha_dim, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.alpha_layer_logits = nn.Parameter(torch.zeros(num_inject_layers))

        beta_dim = num_atoms + delta_alpha_dim
        if large_kernel_layer_idx is None:
            large_kernel_layer_idx = num_layers // 2
        self.blocks = nn.ModuleList([
            DepthwiseModBlock(dim, beta_dim=beta_dim, kernel_size=5 if i == large_kernel_layer_idx else 3)
            for i in range(num_layers)
        ])

        self.adapters = nn.ModuleList()
        if atom_pool is not None:
            for i, block in enumerate(self.blocks):
                self.adapters.append(MoCRAConvAdapter(block.pw1, atom_pool, site_layer_offset + 2 * i))
                self.adapters.append(MoCRAConvAdapter(block.pw2, atom_pool, site_layer_offset + 2 * i + 1))

        self.head_half = nn.Conv2d(dim, tail_dim * u * u, kernel_size=3, padding=1)
        self.tail = nn.Conv2d(tail_dim, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.tail.bias)

    def estimate_peak_bytes(self, h: int, w: int, elem_size: int = 2, batch: int = 1) -> int:
        """Conservative estimate of the activation memory of one full-frame pass."""
        u = self.unshuffle
        hh, hw = (h + u - 1) // u, (w + u - 1) // u
        native_ch = self.in_channels + 12 + 9
        half_ch = self.in_channels * u * u + self.guidance_dim + 6 * self.dim
        est = elem_size * batch * (h * w * native_ch + hh * hw * half_ch)
        return int(est * 1.5)

    def build_guidance(self, bb_latent: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor | None:
        """Project the center-frame backbone latent and resize it to the half-resolution full frame.

        Windows are sliced from the result with half-scale coordinates, the same
        mapping used for the upsampled coarse output.
        """
        if self.guidance_proj is None:
            return None
        g = self.guidance_proj(bb_latent)
        return F.interpolate(g, size=out_hw, mode='bilinear', align_corners=False)

    def compute_beta(
        self,
        alpha_global: torch.Tensor,
        hr_center: torch.Tensor,
        sobel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FiLM input: site-pooled routing [B, K] joined with a Sobel summary of the window."""
        layer_w = self.alpha_layer_logits.softmax(dim=0).view(1, -1, 1)
        a_pool = (alpha_global * layer_w).sum(dim=1)
        if sobel is None:
            sobel = sobel_magnitude(hr_center)
        delta = self.delta_alpha_conv(sobel).flatten(1)
        return torch.cat([a_pool, delta], dim=-1)

    def forward(
        self,
        hr_center: torch.Tensor,
        y_low: torch.Tensor,
        alpha_global: torch.Tensor,
        hr_prev: torch.Tensor | None = None,
        hr_next: torch.Tensor | None = None,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine one native window.

        Args:
            hr_center: [B, 3, H, W] degraded center frame.
            y_low: [B, 3, H, W] coarse output upsampled to native resolution.
            alpha_global: [B, L, K] center-frame routing over all sites.
            hr_prev, hr_next: adjacent degraded frames (the center frame is reused when absent).
            guidance: [B, G, ceil(H/u), ceil(W/u)] window of the guidance latent (zeros when None).
        Returns:
            [B, 3, H, W] restored window.
        """
        B, _, H, W = hr_center.shape
        sobel = sobel_magnitude(hr_center)
        parts: list[torch.Tensor] = [y_low, hr_center, sobel]
        if self.use_neighbor_frames:
            prev = hr_prev if hr_prev is not None else hr_center
            nxt = hr_next if hr_next is not None else hr_center
            parts.extend([prev, nxt, (hr_center - prev).abs(), (hr_center - nxt).abs()])
        x = torch.cat(parts, dim=1)

        u = self.unshuffle
        ph = (u - H % u) % u
        pw = (u - W % u) % u
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        hh, hw = (H + ph) // u, (W + pw) // u
        x = F.pixel_unshuffle(x, u)

        if self.guidance_dim > 0:
            if guidance is None:
                guidance = x.new_zeros((B, self.guidance_dim, hh, hw))
            elif guidance.shape[-2:] != (hh, hw):
                guidance = F.interpolate(guidance, size=(hh, hw), mode='bilinear', align_corners=False)
            x = torch.cat([x, guidance.to(x.dtype)], dim=1)

        x = self.stem(x)
        beta = self.compute_beta(alpha_global, hr_center, sobel=sobel)

        if self.num_atom_sites > 0:
            off = self.site_layer_offset
            alpha_sites = alpha_global[:, off: off + self.num_atom_sites]
            for i, block in enumerate(self.blocks):
                x = block(
                    x, beta,
                    adapter_pw1=self.adapters[2 * i],
                    adapter_pw2=self.adapters[2 * i + 1],
                    alpha_pw1=alpha_sites[:, 2 * i],
                    alpha_pw2=alpha_sites[:, 2 * i + 1],
                )
        else:
            for block in self.blocks:
                x = block(x, beta)

        res = F.pixel_shuffle(self.head_half(x), u)
        res = self.tail(res)
        if ph or pw:
            res = res[..., :H, :W]
        return y_low + res


__all__ = ['HFGuidedRefiner', 'MoCRAConvAdapter', 'DepthwiseModBlock', 'sobel_magnitude']
