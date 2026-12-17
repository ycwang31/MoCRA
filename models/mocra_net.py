"""MoCRA: Mixture of Compositional Rank-1 Atoms for 4K all-in-one video restoration.

A window of T degraded frames is reduced once to an aspect-preserving coarse
view (short side ``bb_short_side``). On that view the Atom Composer emits the
routing tensor and the coarse branch restores global photometry; only the
refiner reads native pixels, adding a fine-band residual to the upsampled
coarse output. Training replays this path: the dataset provides the coarse view
of the whole window together with a native crop and its ``crop_box``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mocra.atom import AtomPool, MoCRAAdapter
from .mocra.backbone import MoCRABackbone
from .mocra.composer import AtomComposer
from .mocra.refiner import HFGuidedRefiner


def _pad_to_multiple(x: torch.Tensor, factor: int) -> tuple[torch.Tensor, int, int]:
    H, W = x.shape[-2:]
    ph = (factor - H % factor) % factor
    pw = (factor - W % factor) % factor
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    return x, ph, pw


def _cosine_taper(h: int, w: int, overlap: int, device: torch.device) -> torch.Tensor:
    """Strictly positive 2D cosine taper for blending overlapping windows.

    The ramp samples sin^2 on the open interval (0, pi/2), so a single window
    blends exactly: output * taper / taper == output.
    """
    def ramp(n: int) -> torch.Tensor:
        if overlap <= 0:
            return torch.ones(n, device=device)
        ov = min(overlap, n // 2)
        if ov == 0:
            return torch.ones(n, device=device)
        ramp_vec = torch.ones(n, device=device)
        t = torch.linspace(0, torch.pi / 2, ov + 2, device=device)[1:-1]
        edge = torch.sin(t) ** 2
        ramp_vec[:ov] = edge
        ramp_vec[-ov:] = edge.flip(0)
        return ramp_vec

    return ramp(h).unsqueeze(1) * ramp(w).unsqueeze(0)


def aspect_size(h: int, w: int, short_side: int, multiple: int = 32) -> tuple[int, int]:
    """Aspect-preserving size with the short side close to ``short_side``.

    Both sides are rounded to ``multiple``. Training and inference build the
    coarse view with this same mapping.
    """
    if h <= w:
        nh, nw = short_side, round(w / h * short_side)
    else:
        nw, nh = short_side, round(h / w * short_side)
    nh = max(multiple, int(round(nh / multiple)) * multiple)
    nw = max(multiple, int(round(nw / multiple)) * multiple)
    return nh, nw


class MoCRANet(nn.Module):
    """MoCRA restoration network. Defaults reproduce the paper configuration (3.64M parameters).

    Args:
        num_frames: window length T (odd).
        base_dim: backbone width.
        num_blocks: backbone blocks; each block holds four injection sites.
        num_atoms: K, rank-1 atoms per site.
        atom_topk: r, active atoms per frame and site.
        unshuffle_factor: pixel-unshuffle factor of the backbone stem.
        refiner_dim: refiner width at half resolution.
        refiner_layers: refiner blocks; each block holds two injection sites.
        refiner_unshuffle: pixel-unshuffle factor of the refiner.
        refiner_guidance_dim: channels of the cross-scale guidance.
        attn_heads: channel-attention heads.
        mlp_ratio: expansion ratio of the gated feed-forward network.
        dca_temperature: routing softmax temperature of the Atom Composer.
        dca_noise_std: routing exploration noise used during training.
        dca_short_side: short side of the view read by the Atom Composer.
        bb_short_side: short side of the coarse view read by the backbone.
        dca_head_dim: per-frame width of the factorized routing head.
        dca_attn_layers: register-token self-attention layers.
        dca_proj_hidden: hidden width of the register-token projection.
        atom_init_scale: initialization scale of the atoms.
        grad_checkpoint: checkpoint backbone activations during training.
    """

    def __init__(
        self,
        num_frames: int = 5,
        base_dim: int = 64,
        num_blocks: int = 14,
        num_atoms: int = 96,
        atom_topk: int = 12,
        unshuffle_factor: int = 4,
        refiner_dim: int = 64,
        refiner_layers: int = 6,
        refiner_unshuffle: int = 2,
        refiner_guidance_dim: int = 32,
        attn_heads: int = 4,
        mlp_ratio: float = 2.0,
        dca_temperature: float = 1.0,
        dca_noise_std: float = 0.3,
        dca_short_side: int = 256,
        bb_short_side: int = 512,
        dca_head_dim: int = 128,
        dca_attn_layers: int = 1,
        dca_proj_hidden: int = 192,
        atom_init_scale: float = 0.02,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if num_frames < 1 or num_frames % 2 == 0:
            raise ValueError(f'num_frames must be a positive odd int, got {num_frames}')

        self.num_frames = num_frames
        self.base_dim = base_dim
        self.num_blocks = num_blocks
        self.num_atoms = num_atoms
        self.atom_topk = atom_topk
        self.unshuffle_factor = unshuffle_factor
        self.dca_short_side = dca_short_side
        self.bb_short_side = bb_short_side

        unshuf_ch = 3 * unshuffle_factor * unshuffle_factor
        self.stem = nn.Conv2d(unshuf_ch, base_dim, kernel_size=3, padding=1)
        self.head = nn.Conv2d(base_dim, unshuf_ch, kernel_size=3, padding=1)

        self.backbone = MoCRABackbone(
            dim=base_dim, num_blocks=num_blocks, num_heads=attn_heads, mlp_ratio=mlp_ratio,
            num_frames=num_frames, use_checkpoint=grad_checkpoint,
        )

        injection_dims = self.backbone.injection_dims()
        L_bb = len(injection_dims)
        self.num_bb_layers = L_bb
        refiner_site_dims = [(refiner_dim, refiner_dim)] * (2 * refiner_layers)
        L = L_bb + len(refiner_site_dims)
        self.num_layers = L
        self.atom_pool = AtomPool(
            num_layers=L, num_atoms=num_atoms, d_pairs=injection_dims + refiner_site_dims,
            topk=atom_topk, init_scale=atom_init_scale,
        )

        adapters: list[MoCRAAdapter] = []
        for b_idx, block in enumerate(self.backbone.blocks):
            for slot, lin in enumerate((block.attn.qkv, block.attn.proj, block.ffn.fc1, block.ffn.fc2)):
                adapters.append(MoCRAAdapter(base_linear=lin, atom_pool=self.atom_pool, layer_idx=b_idx * 4 + slot))
        self.adapters = nn.ModuleList(adapters)

        self.dca = AtomComposer(
            in_channels=num_frames * unshuf_ch,
            num_frames=num_frames, num_layers=L, num_atoms=num_atoms,
            topk=atom_topk, temperature=dca_temperature, noise_std=dca_noise_std,
            head_dim=dca_head_dim, attn_layers=dca_attn_layers, proj_hidden=dca_proj_hidden,
        )

        self.refiner = HFGuidedRefiner(
            dim=refiner_dim, num_layers=refiner_layers,
            num_atoms=num_atoms, num_inject_layers=L,
            unshuffle=refiner_unshuffle,
            guidance_dim=refiner_guidance_dim, guidance_in_dim=base_dim,
            atom_pool=self.atom_pool, site_layer_offset=L_bb,
        )

    def set_routing_temperature(self, temperature: float) -> None:
        self.dca.set_temperature(temperature)

    def set_routing_noise_std(self, noise_std: float) -> None:
        self.dca.set_noise_std(noise_std)

    def _composer_input(self, frames: torch.Tensor) -> torch.Tensor:
        """Pixel-unshuffle every frame and stack the window along channels."""
        B, T, C, H, W = frames.shape
        flat, _, _ = _pad_to_multiple(frames.reshape(B * T, C, H, W), self.unshuffle_factor)
        unshuffled = F.pixel_unshuffle(flat, self.unshuffle_factor)
        return unshuffled.view(B, T * unshuffled.shape[1], *unshuffled.shape[-2:])

    def _compute_alpha(self, frames: torch.Tensor) -> torch.Tensor:
        """Routing tensor [B, T, L, K] from the whole window reduced to ``dca_short_side``."""
        B, T, C, H, W = frames.shape
        dh, dw = aspect_size(H, W, self.dca_short_side)
        if (H, W) != (dh, dw):
            flat = F.interpolate(
                frames.reshape(B * T, C, H, W), size=(dh, dw),
                mode='bilinear', align_corners=False, antialias=True,
            )
            frames = flat.view(B, T, C, dh, dw)
        return self.dca(self._composer_input(frames))

    def _slice_crops(self, full: torch.Tensor, crop_box: torch.Tensor, cs: int, scale: int = 1) -> torch.Tensor:
        """Slice each sample's window from a full-frame tensor.

        ``crop_box`` is [B, 5] = (top, left, size, full_h, full_w) in native
        coordinates; ``scale`` slices the same window from a tensor at
        1/scale resolution. Crop corners are even, so half-scale slicing is exact.
        """
        span = (cs + scale - 1) // scale
        outs = []
        for b in range(full.shape[0]):
            top = int(crop_box[b, 0]) // scale
            left = int(crop_box[b, 1]) // scale
            outs.append(full[b: b + 1, :, top: top + span, left: left + span])
        return torch.cat(outs, dim=0)

    def _backbone_pass(
        self, frames: torch.Tensor, alpha: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Stem, backbone, head and pixel-shuffle on the coarse view.

        Returns the per-frame coarse outputs (training only, else None), the
        center-frame coarse output and the center-frame backbone latent.
        """
        B, T, C, H, W = frames.shape
        unshuf = self.unshuffle_factor
        flat, ph, pw = _pad_to_multiple(frames.reshape(B * T, C, H, W), unshuf)
        stem_out = self.stem(F.pixel_unshuffle(flat, unshuf))

        bb_out, bb_center = self.backbone(stem_out, list(self.adapters), alpha[..., : self.num_bb_layers, :])

        y_center = F.pixel_shuffle(self.head(bb_center), unshuf)
        if ph or pw:
            y_center = y_center[..., :H, :W]

        y_all = None
        if self.training:
            y_all = F.pixel_shuffle(self.head(bb_out), unshuf)
            if ph or pw:
                y_all = y_all[..., :H, :W]
            y_all = y_all.view(B, T, C, H, W)
        return y_all, y_center, bb_center

    def forward(
        self,
        degraded_frames: torch.Tensor,
        coarse_frames: torch.Tensor | None = None,
        crop_box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Training forward pass.

        With ``coarse_frames`` (the coarse view of the whole window) and
        ``crop_box``, the composer and backbone run on the coarse view and the
        refiner runs on the native crop ``degraded_frames``, as at 4K
        inference. Without them, every branch reads ``degraded_frames``.

        Returns a dict with ``output`` (restored center frame), ``output_coarse``
        (center-frame coarse output), ``output_coarse_all`` (per-frame coarse
        outputs, training only), ``alpha`` and ``atom_pool``.
        """
        B, T, C, H, W = degraded_frames.shape
        if T != self.num_frames:
            raise RuntimeError(f'MoCRANet expects T={self.num_frames}, got {T}.')
        dual = coarse_frames is not None
        bb_src = coarse_frames if dual else degraded_frames

        alpha = self._compute_alpha(bb_src)
        y_all, y_center, bb_latent = self._backbone_pass(bb_src, alpha)

        c = T // 2
        hr_center = degraded_frames[:, c]
        hr_prev = degraded_frames[:, c - 1] if c >= 1 else None
        hr_next = degraded_frames[:, c + 1] if c + 1 < T else None
        alpha_center = alpha[:, c]

        u_ref = self.refiner.unshuffle
        if dual:
            if int(crop_box[:, 3].min()) != int(crop_box[:, 3].max()) or \
                    int(crop_box[:, 4].min()) != int(crop_box[:, 4].max()):
                raise ValueError('All samples of a batch must share the same full-frame size.')
            fh, fw = int(crop_box[0, 3]), int(crop_box[0, 4])
            y_full = F.interpolate(y_center, size=(fh, fw), mode='bilinear', align_corners=False)
            y_crop = self._slice_crops(y_full, crop_box, H)
            guidance_full = self.refiner.build_guidance(
                bb_latent, ((fh + u_ref - 1) // u_ref, (fw + u_ref - 1) // u_ref),
            )
            guidance = (
                self._slice_crops(guidance_full, crop_box, H, scale=u_ref)
                if guidance_full is not None else None
            )
            output = self.refiner(
                hr_center, y_crop, alpha_center, hr_prev=hr_prev, hr_next=hr_next, guidance=guidance,
            )
        else:
            guidance = self.refiner.build_guidance(
                bb_latent, ((H + u_ref - 1) // u_ref, (W + u_ref - 1) // u_ref),
            )
            output = self.refiner(
                hr_center, y_center, alpha_center, hr_prev=hr_prev, hr_next=hr_next, guidance=guidance,
            )

        return {
            'output': output,
            'output_coarse': y_center,
            'output_coarse_all': y_all,
            'alpha': alpha,
            'atom_pool': self.atom_pool,
        }

    @torch.no_grad()
    def inference(self, degraded_frames: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        """Single-resolution inference; the input is resized to the target size first."""
        B, T, C, H, W = degraded_frames.shape
        if H != target_h or W != target_w:
            flat = F.interpolate(
                degraded_frames.reshape(B * T, C, H, W), size=(target_h, target_w),
                mode='bilinear', align_corners=False, antialias=(H > target_h or W > target_w),
            )
            degraded_frames = flat.view(B, T, C, target_h, target_w)
        return self.forward(degraded_frames)['output']

    @torch.no_grad()
    def inference_tiled(
        self,
        degraded_frames: torch.Tensor,
        target_h: int,
        target_w: int,
        tile_size: int = 1024,
        overlap: int = 32,
        tile_batch: int = 8,
        force_tile: bool = False,
    ) -> torch.Tensor:
        """Native-resolution inference.

        1. Reduce the whole window to the coarse view (short side ``bb_short_side``).
        2. Run the Atom Composer and the backbone once on that view; project the
           center-frame latent to the half-resolution guidance of the full frame.
        3. Upsample the coarse output to native resolution.
        4. Run the refiner on the full frame in one pass. Overlapping
           cosine-tapered tiles are used only when the activation estimate
           exceeds half of the free device memory or CUDA reports an
           out-of-memory error.

        Routing, coarse output and guidance are computed once and sliced per
        window with the coordinate mapping of the training crops.

        Args:
            tile_size: tile size of the fallback tiling.
            overlap: overlap of the fallback tiles.
            tile_batch: tiles per refiner call in the fallback.
            force_tile: always use the tiled refiner.
        """
        B, T, C, H, W = degraded_frames.shape
        if H != target_h or W != target_w:
            flat = F.interpolate(
                degraded_frames.reshape(B * T, C, H, W), size=(target_h, target_w),
                mode='bilinear', align_corners=False, antialias=(H > target_h or W > target_w),
            )
            degraded_frames = flat.view(B, T, C, target_h, target_w)
            H, W = target_h, target_w

        u_ref = self.refiner.unshuffle
        orig_h, orig_w = H, W
        pad_h = (u_ref - H % u_ref) % u_ref
        pad_w = (u_ref - W % u_ref) % u_ref
        if pad_h or pad_w:
            flat = F.pad(degraded_frames.reshape(B * T, C, H, W), (0, pad_w, 0, pad_h), mode='reflect')
            H, W = H + pad_h, W + pad_w
            degraded_frames = flat.view(B, T, C, H, W)

        gh, gw = aspect_size(H, W, self.bb_short_side)
        coarse_clip = F.interpolate(
            degraded_frames.reshape(B * T, C, H, W), size=(gh, gw),
            mode='bilinear', align_corners=False, antialias=True,
        ).view(B, T, C, gh, gw)

        alpha_global = self._compute_alpha(coarse_clip)
        _, y_center_coarse, bb_latent = self._backbone_pass(coarse_clip, alpha_global)
        guidance_full = self.refiner.build_guidance(bb_latent, (H // u_ref, W // u_ref))

        if y_center_coarse.shape[-2:] != (H, W):
            y_center_hr = F.interpolate(y_center_coarse, size=(H, W), mode='bilinear', align_corners=False)
        else:
            y_center_hr = y_center_coarse

        c = T // 2
        alpha_center = alpha_global[:, c]
        hr_full = degraded_frames[:, c]
        hr_prev_full = degraded_frames[:, c - 1] if c >= 1 else None
        hr_next_full = degraded_frames[:, c + 1] if c + 1 < T else None

        def _slice(t: torch.Tensor | None, ys: int, xs: int, th_i: int, tw_i: int) -> torch.Tensor | None:
            if t is None:
                return None
            return t[..., ys: ys + th_i, xs: xs + tw_i]

        def _slice_guidance(ys: int, xs: int, th_i: int, tw_i: int) -> torch.Tensor | None:
            if guidance_full is None:
                return None
            return guidance_full[..., ys // u_ref: (ys + th_i) // u_ref, xs // u_ref: (xs + tw_i) // u_ref]

        def _refine_windows(tile_h: int, tile_w: int) -> torch.Tensor:
            """Refine a grid of (tile_h x tile_w) windows and blend them.

            A single full-frame window reduces to the single-pass result, so
            whole-frame and tiled execution share this code.
            """
            tile_h = min(tile_h, H) - (min(tile_h, H) % u_ref)
            tile_w = min(tile_w, W) - (min(tile_w, W) % u_ref)
            stride_h = max(tile_h - overlap, u_ref)
            stride_h -= stride_h % u_ref
            stride_w = max(tile_w - overlap, u_ref)
            stride_w -= stride_w % u_ref

            y_starts = list(range(0, max(H - tile_h, 0) + 1, stride_h))
            if not y_starts or y_starts[-1] + tile_h < H:
                y_starts.append(max(H - tile_h, 0))
            x_starts = list(range(0, max(W - tile_w, 0) + 1, stride_w))
            if not x_starts or x_starts[-1] + tile_w < W:
                x_starts.append(max(W - tile_w, 0))

            tile_specs: list[tuple[int, int, int, int]] = []
            for ys in y_starts:
                for xs in x_starts:
                    ye = min(ys + tile_h, H)
                    xe = min(xs + tile_w, W)
                    tile_specs.append((ys, xs, ye - ys, xe - xs))

            output = degraded_frames.new_zeros((B, C, H, W))
            weight = degraded_frames.new_zeros((B, 1, H, W))

            first_th, first_tw = tile_specs[0][2], tile_specs[0][3]
            uniform = all(s[2] == first_th and s[3] == first_tw for s in tile_specs)
            eff_batch = max(int(tile_batch), 1) if uniform else 1

            if eff_batch == 1 or len(tile_specs) == 1:
                for ys, xs, th_i, tw_i in tile_specs:
                    out_tile = self.refiner(
                        _slice(hr_full, ys, xs, th_i, tw_i),
                        _slice(y_center_hr, ys, xs, th_i, tw_i),
                        alpha_center,
                        hr_prev=_slice(hr_prev_full, ys, xs, th_i, tw_i),
                        hr_next=_slice(hr_next_full, ys, xs, th_i, tw_i),
                        guidance=_slice_guidance(ys, xs, th_i, tw_i),
                    )
                    taper = _cosine_taper(th_i, tw_i, overlap, out_tile.device).unsqueeze(0).unsqueeze(0)
                    output[..., ys: ys + th_i, xs: xs + tw_i] += out_tile * taper
                    weight[..., ys: ys + th_i, xs: xs + tw_i] += taper
                return output / weight.clamp_min(1e-8)

            taper_full = _cosine_taper(first_th, first_tw, overlap, output.device).unsqueeze(0).unsqueeze(0)
            for i in range(0, len(tile_specs), eff_batch):
                batch_specs = tile_specs[i: i + eff_batch]
                Nb = len(batch_specs)

                def _stack(t: torch.Tensor | None) -> torch.Tensor | None:
                    if t is None:
                        return None
                    stack = torch.stack(
                        [_slice(t, ys, xs, first_th, first_tw) for ys, xs, _, _ in batch_specs], dim=1,
                    )
                    return stack.reshape(B * Nb, *stack.shape[2:])

                guid_flat = None
                if guidance_full is not None:
                    guid_stack = torch.stack(
                        [_slice_guidance(ys, xs, first_th, first_tw) for ys, xs, _, _ in batch_specs], dim=1,
                    )
                    guid_flat = guid_stack.reshape(B * Nb, *guid_stack.shape[2:])

                out_flat = self.refiner(
                    _stack(hr_full),
                    _stack(y_center_hr),
                    alpha_center.repeat_interleave(Nb, dim=0),
                    hr_prev=_stack(hr_prev_full),
                    hr_next=_stack(hr_next_full),
                    guidance=guid_flat,
                )
                out_stack = out_flat.reshape(B, Nb, C, first_th, first_tw)
                for j, (ys, xs, th_i, tw_i) in enumerate(batch_specs):
                    output[..., ys: ys + th_i, xs: xs + tw_i] += out_stack[:, j] * taper_full
                    weight[..., ys: ys + th_i, xs: xs + tw_i] += taper_full
            return output / weight.clamp_min(1e-8)

        explicit_single = tile_size >= max(H, W)
        run_single = explicit_single
        if not run_single and not force_tile:
            if degraded_frames.is_cuda:
                free_bytes, _ = torch.cuda.mem_get_info(degraded_frames.device)
                est = self.refiner.estimate_peak_bytes(H, W, elem_size=degraded_frames.element_size(), batch=B)
                run_single = est <= 0.5 * free_bytes
            else:
                run_single = True

        result: torch.Tensor | None = None
        if run_single:
            if explicit_single or not degraded_frames.is_cuda:
                result = _refine_windows(H, W)
            else:
                try:
                    result = _refine_windows(H, W)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    result = None
        if result is None:
            result = _refine_windows(tile_size, tile_size)

        if pad_h or pad_w:
            result = result[..., :orig_h, :orig_w]
        return result


__all__ = ['MoCRANet', 'aspect_size']
