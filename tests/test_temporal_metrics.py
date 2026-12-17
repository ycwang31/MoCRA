from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch

from metrics.temporal_metrics import TemporalEvaluator


def test_tlpips_uses_pyiqa_image_domain(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _FakeLpips:
        def eval(self) -> "_FakeLpips":
            return self

        def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            assert float(pred.min()) >= 0.0
            assert float(pred.max()) <= 1.0
            assert float(target.min()) >= 0.0
            assert float(target.max()) <= 1.0
            calls.append((pred.detach().clone(), target.detach().clone()))
            return pred.new_tensor([0.25])

    fake_pyiqa = types.SimpleNamespace(
        create_metric=lambda *args, **kwargs: _FakeLpips(),
    )
    monkeypatch.setitem(sys.modules, 'pyiqa', fake_pyiqa)

    flow_dir = tmp_path / 'flow'
    video_dir = flow_dir / '00001'
    video_dir.mkdir(parents=True)
    np.save(video_dir / '00000.npy', np.zeros((2, 2, 2), dtype=np.float32))

    evaluator = TemporalEvaluator({'tlpips', 'warperror'}, flow_dir, torch.device('cpu'))
    pred = torch.tensor(
        [[[[[-0.2, 0.4], [1.2, 0.8]],
           [[0.1, 0.5], [0.9, 1.3]],
           [[0.0, 0.6], [1.1, 0.7]]]]],
        dtype=torch.float32,
    ).squeeze(0)
    prev_pred = torch.zeros_like(pred)

    scores = evaluator.compute_pair(
        prev_pred=prev_pred,
        pred=pred,
        video_name='00001',
        frame_idx=1,
    )

    assert scores['tlpips'] == 0.25
    assert scores['warperror'] >= 0.0
    assert len(calls) == 1
