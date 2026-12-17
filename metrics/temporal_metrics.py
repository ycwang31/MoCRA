"""Temporal consistency metrics: warping error and tLPIPS.

Both metrics use precomputed forward flow of the ground-truth frames. Enable
them by:
  1. adding 'warperror' and/or 'tlpips' to ``eval.metrics`` in the YAML, and
  2. pointing ``data.flow_dir`` at the split's flow directory, i.e.
     ``<dataset_root>/<split>/flow``. ``scripts/precompute_flow.py`` writes
     the flow to ``<dataset_root>/<split>/flow/<video>/<i:05d>.npy``, where
     index ``i`` holds the flow from GT frame i to GT frame i+1, at the native
     frame resolution.

For a pair (previous frame t-1, current frame t) the flow at index t-1 warps
the current prediction back to t-1 and compares it with the previous
prediction. When the temporal subset is empty this module is a no-op.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TEMPORAL_METRICS: tuple[str, ...] = ('warperror', 'tlpips')

TEMPORAL_METRIC_DIRECTIONS: dict[str, str] = {
    'warperror': '↓',
    'tlpips':    '↓',
}


def _warp_image(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp ``image`` ([B,3,H,W]) by optical flow ``flow`` ([B,2,H,W]).

    Flow is in pixels (x: column, y: row) and is sampled bilinearly.
    """
    B, _, H, W = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=image.device, dtype=image.dtype),
        torch.arange(W, device=image.device, dtype=image.dtype),
        indexing='ij',
    )
    grid_x = (xx[None] + flow[:, 0]) / max(W - 1, 1) * 2 - 1
    grid_y = (yy[None] + flow[:, 1]) / max(H - 1, 1) * 2 - 1
    grid = torch.stack([grid_x, grid_y], dim=-1)
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='border', align_corners=True)


class TemporalEvaluator:
    """Pair-wise temporal metric helper. No-op when ``metric_names`` is empty."""

    def __init__(
        self,
        metric_names,
        flow_dir: str | Path | None,
        device: torch.device,
    ) -> None:
        self.metric_names = set(metric_names)
        self.device = device
        self.flow_dir = Path(flow_dir) if flow_dir else None

        self._lpips_fn = None
        if 'tlpips' in self.metric_names:
            try:
                import pyiqa
                self._lpips_fn = pyiqa.create_metric('lpips', device=device, net='alex')
                self._lpips_fn.eval()
            except ImportError:
                self.metric_names.discard('tlpips')

    def active(self) -> bool:
        return bool(self.metric_names)

    def handles(self, metric_name: str) -> bool:
        return metric_name.lower() in self.metric_names

    def _load_flow(self, video_name: str, frame_idx: int) -> torch.Tensor | None:
        if self.flow_dir is None or video_name is None:
            return None
        path = self.flow_dir / video_name / f'{frame_idx:05d}.npy'
        if not path.exists():
            return None
        arr = np.load(str(path))
        if arr.ndim == 3 and arr.shape[0] == 2:
            arr = arr.transpose(1, 2, 0)
        t = torch.from_numpy(arr).float().to(self.device)
        return t.permute(2, 0, 1).unsqueeze(0)

    @torch.no_grad()
    def compute_pair(
        self,
        prev_pred: torch.Tensor,
        pred: torch.Tensor,
        gt: torch.Tensor | None = None,
        video_name: str | None = None,
        frame_idx: int | None = None,
    ) -> dict[str, float]:
        """Compute the requested temporal metrics for a (t-1, t) prediction pair.

        ``frame_idx`` is the global index t of the center frame. The flow at
        index t-1 maps frame t-1 to frame t, so the current prediction is
        warped back to t-1 and compared with the previous prediction.
        """
        out: dict[str, float] = {}

        flow_gt = (
            self._load_flow(video_name, frame_idx - 1)
            if frame_idx is not None and frame_idx >= 1 else None
        )

        if flow_gt is not None:
            pred_img = pred.float().clamp(0.0, 1.0)
            prev_pred_img = prev_pred.float().clamp(0.0, 1.0)

            recon_prev = _warp_image(pred_img, flow_gt).clamp(0.0, 1.0)
            if 'warperror' in self.metric_names:
                out['warperror'] = float(torch.abs(recon_prev - prev_pred_img).mean().item())
            if 'tlpips' in self.metric_names and self._lpips_fn is not None:
                out['tlpips'] = float(self._lpips_fn(recon_prev, prev_pred_img).mean().item())

        return out
