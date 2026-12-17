"""No-reference perceptual metrics MUSIQ and MANIQA (pyiqa)."""

from __future__ import annotations

import torch
import torch.nn as nn

NR_METRICS: tuple[str, ...] = ('musiq', 'maniqa')

NR_METRIC_DIRECTIONS: dict[str, str] = {
    'musiq':  '↑',
    'maniqa': '↑',
}

_PYIQA_NAMES: dict[str, str] = {
    'musiq':  'musiq',
    'maniqa': 'maniqa',
}


def build_nr_metric(
    name: str,
    device: torch.device,
    pretrained_model_path: str | None = None,
) -> nn.Module:
    """Build a pyiqa no-reference metric.

    Args:
        name: one of ``NR_METRICS``.
        device: target device.
        pretrained_model_path: optional explicit weight path passed straight to
            ``pyiqa.create_metric``.
    """
    name = name.lower()
    if name not in _PYIQA_NAMES:
        raise ValueError(f'Unknown NR metric: {name}; expected one of {NR_METRICS}')
    try:
        import pyiqa
    except ImportError as e:
        raise ImportError(f'pyiqa is required for {name}. Install: pip install pyiqa') from e
    kwargs: dict = {}
    if pretrained_model_path:
        kwargs['pretrained_model_path'] = pretrained_model_path
    metric = pyiqa.create_metric(_PYIQA_NAMES[name], device=device, **kwargs)
    metric.eval()
    return metric
