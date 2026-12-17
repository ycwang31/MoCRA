"""Precompute ground-truth optical flow with RAFT for temporal evaluation.

Training uses no optical flow. The saved flow feeds the temporal metrics
``warperror`` and ``tlpips`` of ``test.py``: for a frame pair (t-1, t) the flow
at index t-1 warps the current prediction back to t-1.

Expected data layout:
    dataset_root/
      {split}/gt/{video}/ 00000.JPG, 00001.JPG, ...
Output:
    dataset_root/
      {split}/flow/{video}/ 00000.npy, 00001.npy, ...
where index i stores flow(GT_i -> GT_{i+1}) at the native frame resolution.
Use ``--max_side 1920`` to bound the RAFT computation resolution on 4K frames;
the flow is scaled back to the native resolution before saving.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Precompute ground-truth optical flow with RAFT')
    parser.add_argument('--data_root', type=str, required=True, help='Dataset root directory')
    parser.add_argument('--splits', nargs='+', default=['test'], help='Splits to process')
    parser.add_argument('--raft_model', type=str, default='raft-sintel.pth', help='RAFT checkpoint path')
    parser.add_argument('--raft_dir', type=str, default='RAFT/core', help='RAFT source directory')
    parser.add_argument('--iters', type=int, default=20, help='Number of RAFT iterations')
    parser.add_argument(
        '--max_side',
        type=int,
        default=0,
        help='Long-side limit for the RAFT computation; 0 keeps the native resolution. '
             'The flow is always saved at the native resolution (1920 is recommended for 4K).',
    )
    return parser.parse_args()


def load_raft(model_path: str, raft_dir: str, device: torch.device):
    """Load the RAFT model."""
    sys.path.insert(0, raft_dir)
    from raft import RAFT
    from argparse import Namespace

    raft_args = Namespace(
        model=model_path,
        small=False,
        mixed_precision=True,
        alternate_corr=False,
    )
    model = torch.nn.DataParallel(RAFT(raft_args))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.module.to(device)
    model.eval()
    return model


def compute_flow(
    model,
    img1: np.ndarray,
    img2: np.ndarray,
    device: torch.device,
    iters: int = 20,
    max_side: int = 0,
) -> np.ndarray:
    """Compute the optical flow between two frames.

    Args:
        model: RAFT model.
        img1: [H, W, 3] uint8 BGR image.
        img2: [H, W, 3] uint8 BGR image.

    Returns:
        flow: [H, W, 2] float32 optical flow (dx, dy) at the native resolution.
    """
    h, w = img1.shape[:2]
    input_h, input_w = h, w
    scale_x = 1.0
    scale_y = 1.0

    if max_side > 0 and max(h, w) > max_side:
        resize_scale = max_side / max(h, w)
        input_w = max(8, int(round(w * resize_scale)))
        input_h = max(8, int(round(h * resize_scale)))
        img1 = cv2.resize(img1, (input_w, input_h), interpolation=cv2.INTER_AREA)
        img2 = cv2.resize(img2, (input_w, input_h), interpolation=cv2.INTER_AREA)
        scale_x = w / input_w
        scale_y = h / input_h

    img1_t = torch.from_numpy(img1).permute(2, 0, 1).float().unsqueeze(0).to(device)
    img2_t = torch.from_numpy(img2).permute(2, 0, 1).float().unsqueeze(0).to(device)

    pad_h = (8 - input_h % 8) % 8
    pad_w = (8 - input_w % 8) % 8
    if pad_h > 0 or pad_w > 0:
        img1_t = torch.nn.functional.pad(img1_t, [0, pad_w, 0, pad_h], mode='replicate')
        img2_t = torch.nn.functional.pad(img2_t, [0, pad_w, 0, pad_h], mode='replicate')

    with torch.no_grad():
        _, flow_up = model(img1_t, img2_t, iters=iters, test_mode=True)

    flow = flow_up[0].permute(1, 2, 0).cpu().numpy()[:input_h, :input_w]
    if input_h != h or input_w != w:
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= scale_x
        flow[..., 1] *= scale_y
    return flow


def process_video(
    model,
    gt_dir: Path,
    flow_dir: Path,
    device: torch.device,
    iters: int,
    max_side: int,
) -> None:
    """Process one video sequence."""
    if not gt_dir.exists():
        return

    flow_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(
        p for p in gt_dir.iterdir()
        if p.suffix.lower() in ('.png', '.jpg', '.jpeg')
    )
    if len(frames) < 2:
        return

    for i in range(len(frames) - 1):
        flow_path = flow_dir / f'{i:05d}.npy'
        if flow_path.exists():
            continue
        img1 = cv2.imread(str(frames[i]))
        img2 = cv2.imread(str(frames[i + 1]))
        flow = compute_flow(model, img1, img2, device, iters, max_side)
        np.save(str(flow_path), flow.astype(np.float32))


def main() -> None:
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'[RAFT] loading model: {args.raft_model}')
    if args.max_side > 0:
        print(f'[RAFT] long-side limit: {args.max_side}; flow is saved at the native resolution')
    model = load_raft(args.raft_model, args.raft_dir, device)

    data_root = Path(args.data_root)
    for split in args.splits:
        split_dir = data_root / split
        if not split_dir.exists():
            alt = data_root / split.capitalize()
            if alt.exists():
                split_dir = alt
            else:
                alt = data_root / split.lower()
                if alt.exists():
                    split_dir = alt
                else:
                    print(f'[Skip] {split_dir} does not exist')
                    continue

        gt_root = split_dir / 'gt'
        flow_root = split_dir / 'flow'

        if not gt_root.exists():
            print(f'[Skip] {gt_root} does not exist')
            continue

        videos = sorted(d.name for d in gt_root.iterdir() if d.is_dir())
        print(f'[{split_dir.name}] processing {len(videos)} video sequences')

        for video_name in tqdm(videos, desc=f'{split_dir.name}'):
            process_video(
                model,
                gt_dir=gt_root / video_name,
                flow_dir=flow_root / video_name,
                device=device,
                iters=args.iters,
                max_side=args.max_side,
            )

    print('[Done] optical flow precomputation finished')


if __name__ == '__main__':
    main()
