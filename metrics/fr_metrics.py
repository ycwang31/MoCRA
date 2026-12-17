"""Full-reference perceptual metric LPIPS (pyiqa).

PSNR and SSIM are computed in ``utils`` with the skimage implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

FR_METRICS: tuple[str, ...] = ('lpips',)


FR_METRIC_DIRECTIONS: dict[str, str] = {
    'lpips': '↓',
}

_PYIQA_NAMES: dict[str, str] = {
    'lpips': 'lpips',
}


def build_fr_metric(name: str, device: torch.device) -> nn.Module:
    """Build the pyiqa LPIPS metric; pyiqa is imported on first call."""
    name = name.lower()
    if name not in _PYIQA_NAMES:
        raise ValueError(f'Unknown FR metric: {name}; expected one of {FR_METRICS}')
    try:
        import pyiqa
    except ImportError as e:
        raise ImportError(f'pyiqa is required for {name}. Install: pip install pyiqa') from e

    kwargs: dict = {}
    if name == 'lpips':
        kwargs['net'] = 'alex'
    metric = pyiqa.create_metric(_PYIQA_NAMES[name], device=device, **kwargs)
    metric.eval()
    return metric
