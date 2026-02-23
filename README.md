# Multi-Task Perception Network

A PyTorch implementation of a **multi-task learning** architecture for joint **semantic segmentation**, **monocular depth estimation**, and **surface normal prediction** from a single RGB image.

One shared encoder extracts features that are decoded by three task-specific heads, using **uncertainty-based loss weighting** (Kendall et al., CVPR 2018) to automatically balance gradients across tasks.

![Architecture](docs/architecture.png)

```
Input Image → [Shared ResNet Encoder] → ┬→ Segmentation Head → Per-pixel class labels
                                         ├→ Depth Head        → Per-pixel depth map
                                         └→ Normals Head      → Per-pixel surface normals
```

## Key Features

- **Shared backbone** (ResNet-18/34/50) with pretrained ImageNet weights
- **ASPP decoders** with skip connections for multi-scale feature fusion
- **Uncertainty weighting** — learns task importance automatically during training
- **Modular design** — enable/disable any task via config
- **Full pipeline** — training, evaluation, visualization, and demo inference
- **Synthetic data mode** — test the full pipeline instantly with no downloads

## Project Structure

```
multi_task_perception/
├── configs/
│   └── default.yaml          # All hyperparameters in one place
├── src/
│   ├── models/
│   │   ├── backbone.py       # Shared ResNet encoder with multi-scale outputs
│   │   ├── decoders.py       # ASPP + task-specific decoder heads
│   │   └── multi_task_net.py # Full multi-task model
│   ├── data/
│   │   ├── dataset.py        # NYUv2 + synthetic dataset loaders
│   │   └── transforms.py     # Synchronized multi-task augmentations
│   ├── losses/
│   │   └── multi_task_loss.py # Per-task losses + uncertainty weighting
│   └── utils/
│       ├── metrics.py        # mIoU, depth error, angular error, etc.
│       └── visualization.py  # Prediction visualizations & training curves
├── train.py                  # Full training loop with checkpointing
├── evaluate.py               # Load checkpoint & compute all metrics
├── demo.py                   # Run inference on your own images
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train on Synthetic Data (No Downloads)

```bash
python train.py --config configs/default.yaml --synthetic --epochs 20
```

This generates procedural scenes with geometric shapes and trains the full pipeline. Great for verifying everything works before committing to real data.

### 3. Train on NYU Depth V2

Download the preprocessed NYUv2 dataset:

```bash
# Option A: Use the standard preprocessed version
# Download from: https://www.dropbox.com/sh/86nssgwm6hm3vkb/AACrnUQ4GxpdrBbLjb6n-mWNa
# Place files in data/nyuv2/train/ and data/nyuv2/test/

# Option B: Use the MTAN preprocessed version
# https://github.com/lorenmt/mtan
```

Expected format:
```
data/nyuv2/
├── train/
│   ├── images.npy    # [N, 3, H, W] float32
│   ├── labels.npy    # [N, H, W] int32 (13 classes)
│   ├── depths.npy    # [N, H, W] float32 (meters)
│   └── normals.npy   # [N, 3, H, W] float32 (unit vectors)
└── test/
    └── (same structure)
```

Then train:

```bash
python train.py --config configs/default.yaml
```

### 4. Evaluate

```bash
python evaluate.py --checkpoint checkpoints/best.pth
```

### 5. Run on Your Own Images

```bash
python demo.py --checkpoint checkpoints/best.pth --image photo.jpg
python demo.py --checkpoint checkpoints/best.pth --image-dir my_photos/
```

## Architecture Details

### Shared Encoder

The encoder is a standard ResNet (default: ResNet-18) pretrained on ImageNet. It produces feature maps at 4 scales:

| Stage | Resolution | Channels | What It Captures |
|-------|-----------|----------|-----------------|
| 1 | H/4 × W/4 | 64 | Edges, textures |
| 2 | H/8 × W/8 | 128 | Parts, patterns |
| 3 | H/16 × W/16 | 256 | Object parts |
| 4 | H/32 × W/32 | 512 | Object identity |

### Task Decoders

Each task head uses the same decoder architecture:
1. **ASPP** on the deepest features (multi-scale context via dilated convolutions)
2. **Progressive upsampling** with skip connections from the encoder
3. **Task-specific output layer** (classification, regression, or normalization)

### Loss Balancing

The naive approach of `L_total = L_seg + L_depth + L_normals` fails because losses have different scales. We implement two strategies:

**Fixed weights:** Manual tuning via config. Simple but requires experimentation.

**Uncertainty weighting** (default): Each task has a learnable log-variance parameter σ². The effective loss becomes:

```
L_total = Σ (L_task / 2σ² + log σ)
```

Tasks the model is uncertain about get automatically down-weighted. This is the approach from Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses" (CVPR 2018).

## Configuration

All hyperparameters live in `configs/default.yaml`. Key settings:

```yaml
model:
  backbone: "resnet18"      # resnet18, resnet34, resnet50
  pretrained: true

loss:
  weighting: "uncertainty"  # "fixed" or "uncertainty"

training:
  batch_size: 8
  epochs: 100
  learning_rate: 0.0001
  scheduler: "cosine"
```

## Metrics

| Task | Metric | Description |
|------|--------|-------------|
| Segmentation | mIoU | Mean Intersection over Union across classes |
| Segmentation | Pixel Acc | % correctly classified pixels |
| Depth | Abs Rel | Mean |pred−gt| / gt |
| Depth | RMSE | Root Mean Squared Error |
| Depth | δ < 1.25 | % pixels within 25% of true depth |
| Normals | Mean Error | Average angular error in degrees |
| Normals | Within 11.25° | % pixels within 11.25° of true normal |

## Monitoring

Training logs to TensorBoard:

```bash
tensorboard --logdir runs/
```

Visualizations are saved automatically in `checkpoints/visualizations/`.

## References

- Kendall, A., Gal, Y., & Cipolla, R. (2018). *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics.* CVPR.
- Liu, S., Johns, E., & Davison, A. J. (2019). *End-to-End Multi-Task Learning with Attention.* CVPR (MTAN).
- Chen, L. C., et al. (2018). *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation.* ECCV (DeepLabV3+).
- Silberman, N., et al. (2012). *Indoor Segmentation and Support Inference from RGBD Images.* ECCV (NYUv2).

## License

MIT
