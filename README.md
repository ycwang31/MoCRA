<div align="center">

<h1>MoCRA: Mixture of Compositional Rank-1 Atoms for 4K All-in-One Video Restoration</h1>

<p>
  <a href="https://arxiv.org/abs/2608.01829"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://pan.baidu.com/s/19aVflpAvC817qipCfw5bpQ?pwd=sffp"><img src="https://img.shields.io/badge/Dataset-UHV--4K--AIO-2932e1.svg?logo=baidu&logoColor=white" alt="UHV-4K-AIO Dataset"></a>
</p>

<p>
<a href="https://ycwang31.github.io/">Yongcong Wang</a><sup>1</sup>,
Pu Wang<sup>2</sup>,
Hingchin Chen<sup>3</sup>,
Runci Bai<sup>4</sup>,
Yucheng Xin<sup>5</sup>,
Chen Wu<sup>6</sup>,
Guangwei Gao<sup>7</sup>,
Siyuan Yao<sup>8</sup>,
Pengwen Dai<sup>8</sup>,
Zhuoran Zheng<sup>6</sup>,
Chengchao Shen<sup>1,📧</sup>
</p>

<p>
<sup>1</sup>Central South University,
<sup>2</sup>Shenzhen Loop Area Institute,
<sup>3</sup>The Hong Kong University of Science and Technology,<br>
<sup>4</sup>China Academy of Information and Communications Technology,
<sup>5</sup>Shandong Normal University,<br>
<sup>6</sup>National University of Defense Technology,
<sup>7</sup>Nanjing University of Science and Technology,
<sup>8</sup>Sun Yat-sen University
</p>

<p><sup>📧</sup>Corresponding Author</p>

<img src="assets/teaser.png" width="100%" alt="MoCRA teaser">

</div>

<p align="center">
<b>Task-mean PSNR against per-frame 4K runtime</b>; bubble area is proportional to parameter count. No baseline is both faster and more accurate than MoCRA.
</p>

## 🔥 Highlights

- **UHV-4K-AIO benchmark**: 100 native-4K clips with physically modeled haze, rain, sensor noise, and low light rendered over shared depth and motion, and one shared clean ground truth for all four tasks.
- **Band-matched compositional conditioning**: haze and low light survive downsampling while rain and noise live only at native scale, so the degraded window is reduced once to a coarse view for routing and global photometry, and only a shallow refiner reads native pixels.
- **One sparse dictionary of rank-1 atoms**: a single pool of 96 atoms at each of the 68 injection sites (56 in the coarse backbone, 12 in the refiner) is recomposed per frame with 12 active atoms, routed by an Atom Composer that reads a low-resolution view of the whole window.
- **Native 4K without optical flow**: 3.64 M parameters, restoring a native 4K frame in under half a second (0.48 s and 3.9 GiB in FP32 on a V100).
- **One blind model for four tasks**: trained once for dehaze, derain, denoise, and lowlight without degradation labels; best task-mean PSNR among eleven retrained image and video baselines, with warping error at the level of flow-based video models.

## 📖 Abstract

Real-world video arrives hazy, rainy, dark, or noisy, and a deployable restorer faces three demands at once: no degradation label, native 4K output, and stability in playback. Existing methods answer them separately and break on the joint problem, because per-frame degradation readings flip between frames, downsampled proxies erase the rain and noise they are meant to remove, and dense temporal alignment does not fit 4K memory. No paired benchmark even poses that problem, so we build one. UHV-4K-AIO renders physically modeled haze, rain, sensor noise, and low light over the same 100 clean 4K clips with shared depth and motion, and its construction exposes the split MoCRA is built on: haze and low light survive aggressive downsampling, while rain and noise exist only at native scale. Band-matched compositional conditioning follows, spending conditioning capacity, computation, and supervision in the band where each degradation lives. One dictionary of rank-1 atoms, recomposed sparsely per frame, conditions both a once-per-window coarse branch and a shallow native-resolution refiner, with 3.6M parameters and no optical flow. Trained once for all four tasks, MoCRA achieves the best task-mean PSNR among eleven retrained image and video baselines, holds warping error at the level of flow-based video models without estimating motion, and restores native 4K in under half a second, compared with 1.7 seconds for the fastest baseline.

<img src="assets/framework.png" width="100%" alt="MoCRA framework">

<p align="center">
<b>Overview of MoCRA.</b> The window is reduced once to I<sup>↓</sup>, where the composer emits α and the coarse branch restores global photometry; only the refiner reads native pixels. Dashed arrows carry α. Insets: (a) composer, (b) block, (c) refiner.
</p>

## 📦 UHV-4K-AIO Dataset

UHV-4K-AIO is a paired 4K all-in-one video restoration benchmark. It renders haze, rain, sensor noise, and low light over the same 100 clean 4K clips with shared depth and motion; every clip has 25 frames, and the four tasks share one clean ground truth. The 80/20 split gives 1,680 training windows and 420 test windows per task.

| Resource | Link |
| --- | --- |
| UHV-4K-AIO dataset | [Baidu Netdisk](https://pan.baidu.com/s/19aVflpAvC817qipCfw5bpQ?pwd=sffp) |

Arrange the dataset as follows:

```text
dataset_root/
├── train/
│   ├── gt/<clip>/00000.png
│   ├── hazy/<clip>/00000.png
│   ├── rainy/<clip>/00000.png
│   ├── noisy/<clip>/00000.png
│   ├── lowlight/<clip>/00000.png
│   └── flow/<clip>/00000.npy
└── test/
    ├── gt/<clip>/00000.png
    ├── hazy/<clip>/00000.png
    ├── rainy/<clip>/00000.png
    ├── noisy/<clip>/00000.png
    ├── lowlight/<clip>/00000.png
    └── flow/<clip>/00000.npy
```

The split names are case-insensitive. Frame names must use zero-padded indices such as `00000.png`; `.png`, `.jpg`, and `.jpeg` are supported. The default dataset path is `datasets/4kbenchmark` (`data.dataset_root` in the config).

The optional `flow/` directories hold ground-truth optical flow for the temporal metrics (warping error and tLPIPS); training uses no optical flow. Precompute the flow once with RAFT:

```bash
python scripts/precompute_flow.py \
  --data_root datasets/4kbenchmark \
  --splits test \
  --raft_model /path/to/raft-sintel.pth \
  --raft_dir /path/to/RAFT/core \
  --max_side 1920
```

## ⚙️ Requirements

- Python 3.10+
- PyTorch 2.3+
- CUDA-capable GPU

Install the Python dependencies:

```bash
git clone https://github.com/ycwang31/MoCRA.git
cd MoCRA
pip install -r requirements.txt
```

Training uses a local DINOv2 ViT-S/14 backbone for perceptual supervision. Place the DINOv2 repository and weights at the paths expected by `losses.py`:

```bash
mkdir -p pretrained
git clone https://github.com/facebookresearch/dinov2.git pretrained/facebookresearch_dinov2_main
wget -O pretrained/dinov2_vits14_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
```

## 🛠️ Configuration

Set `data.dataset_root` and `data.flow_dir` in the YAML file before training or evaluation.

| Dataset | Configuration |
| --- | --- |
| UHV-4K-AIO | `configs/4kbenchmark.yaml` |

## 🚀 Training

Single-GPU training:

```bash
python train.py --config configs/4kbenchmark.yaml
```

Multi-GPU training with DistributedDataParallel:

```bash
torchrun --nproc_per_node=8 train.py --config configs/4kbenchmark.yaml
```

Resume a run with full optimizer and scheduler state:

```bash
python train.py \
  --config configs/4kbenchmark.yaml \
  --resume checkpoints/4kbenchmark/mocra_net/last.pth
```

Checkpoints are written to `checkpoints/4kbenchmark/mocra_net/`: `epoch_XXXX.pth` every `train.save_every_epochs` epochs and `last.pth` at the end of training. Each checkpoint holds the raw weights (`model`) and their exponential moving average (`model_ema`); evaluation loads `model_ema` when present.

## 📊 Evaluation

Evaluate all four tasks on UHV-4K-AIO (PSNR, SSIM, LPIPS, MUSIQ, MANIQA, warping error, tLPIPS, parameters, FPS, latency, GPU memory):

```bash
python test.py \
  --config configs/4kbenchmark.yaml \
  --checkpoint checkpoints/4kbenchmark/mocra_net/last.pth \
  --task all
```

Add `--save_images` to write all restored frames, or `--save_images N` to write only the N centremost frames of each video; metrics always use every frame. FPS, latency, and GPU memory are measured once at `eval.efficiency_size` (default 2160×3840); override with `--efficiency_size HxW`. Warping error and tLPIPS read the precomputed flow described above. Results are written to `results/4kbenchmark/mocra_net/` as `metrics_per_task.json` and `metrics_summary.md`.

Evaluate real-world frame sequences with the no-reference metrics MUSIQ and MANIQA:

```bash
python test_realworld.py \
  --config configs/4kbenchmark.yaml \
  --checkpoint checkpoints/4kbenchmark/mocra_net/last.pth \
  --task dehaze \
  --video_dir /path/to/video_clips \
  --save_images
```

Each directory under `video_clips` is treated as one clip and should contain sequentially numbered frames.

## 📁 Project Structure

```text
MoCRA/
├── assets/                  # Teaser and framework figures
├── configs/                 # Dataset and experiment configuration
├── data/                    # Video dataset loader and task samplers
├── metrics/                 # LPIPS, MUSIQ, MANIQA, temporal and efficiency metrics
├── models/                  # MoCRA architecture
├── scripts/                 # Optical flow precomputation
├── tests/                   # Smoke and unit tests
├── losses.py                # Training objective
├── train.py                 # Training entry point
├── test.py                  # Paired evaluation entry point
├── test_realworld.py        # No-reference real-world evaluation
└── utils.py                 # Distributed training, evaluation and logging utilities
```

## 🙏 Acknowledgements

We sincerely thank the authors of the following open-source projects for making their code and data publicly available:

- [DINOv2](https://github.com/facebookresearch/dinov2), whose pretrained backbone provides the perceptual supervision used in training.
- [RAFT](https://github.com/princeton-vl/RAFT), used to precompute the ground-truth optical flow for the temporal metrics.
- [pyiqa](https://github.com/chaofengc/IQA-PyTorch), which provides the LPIPS, MUSIQ, and MANIQA metrics.

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{wang2026mocramixturecompositionalrank1,
      title={MoCRA: Mixture of Compositional Rank-1 Atoms for 4K All-in-One Video Restoration}, 
      author={Yongcong Wang and Pu Wang and Hingchin Chen and Runci Bai and Yucheng Xin and Chen Wu and Guangwei Gao and Siyuan Yao and Pengwen Dai and Zhuoran Zheng and Chengchao Shen},
      year={2026},
      eprint={2608.01829},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.01829}, 
}
```

## 📮 Contact Us

If you have any questions, please contact us by email: [ycwang1031@gmail.com](mailto:ycwang1031@gmail.com)
