"""
Visualization Utilities
=========================
Functions to visualize model predictions side-by-side with ground truth.
Useful for qualitative evaluation and debugging.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Dict, Optional
import os


# Color palette for 13 NYUv2 segmentation classes
SEGMENTATION_COLORS = np.array([
    [0, 0, 0],         # 0: background / void
    [128, 0, 0],       # 1: bed
    [0, 128, 0],       # 2: books
    [128, 128, 0],     # 3: ceiling
    [0, 0, 128],       # 4: chair
    [128, 0, 128],     # 5: floor
    [0, 128, 128],     # 6: furniture
    [128, 128, 128],   # 7: objects
    [64, 0, 0],        # 8: painting
    [192, 0, 0],       # 9: sofa
    [64, 128, 0],      # 10: table
    [192, 128, 0],     # 11: tv
    [64, 0, 128],      # 12: wall
], dtype=np.uint8)

CLASS_NAMES = [
    "void", "bed", "books", "ceiling", "chair", "floor",
    "furniture", "objects", "painting", "sofa", "table", "tv", "wall"
]


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization and convert to displayable format."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = image.cpu().numpy().transpose(1, 2, 0)  # CHW → HWC
    img = img * std + mean
    return np.clip(img, 0, 1)


def colorize_segmentation(labels: np.ndarray, num_classes: int = 13) -> np.ndarray:
    """Convert integer labels to an RGB color map."""
    colors = SEGMENTATION_COLORS[:num_classes]
    h, w = labels.shape
    colored = colors[labels.clip(0, num_classes - 1)]
    return colored


def colorize_depth(depth: np.ndarray, vmin: float = 0, vmax: float = 10) -> np.ndarray:
    """Convert depth map to a colored visualization (plasma colormap)."""
    depth_norm = (depth - vmin) / (vmax - vmin + 1e-8)
    depth_norm = np.clip(depth_norm, 0, 1)
    cmap = plt.cm.plasma
    colored = cmap(depth_norm)[..., :3]  # Drop alpha channel
    return colored


def colorize_normals(normals: np.ndarray) -> np.ndarray:
    """
    Convert surface normals to RGB visualization.
    Standard mapping: R=x, G=y, B=z, rescaled from [-1,1] to [0,1].
    """
    return (normals.transpose(1, 2, 0) + 1.0) / 2.0


def visualize_predictions(
    images: torch.Tensor,
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    num_samples: int = 4,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Create a grid visualization: input | seg pred/gt | depth pred/gt | normal pred/gt.

    Args:
        images: [B, 3, H, W] input images (normalized)
        predictions: Dict of model predictions
        targets: Dict of ground truth
        num_samples: Number of samples to visualize
        save_path: If set, save the figure to this path

    Returns:
        matplotlib Figure object
    """
    num_samples = min(num_samples, images.shape[0])

    # Count columns: input + 2 per task (pred & gt)
    tasks = []
    if "segmentation" in predictions:
        tasks.append("segmentation")
    if "depth" in predictions:
        tasks.append("depth")
    if "normals" in predictions:
        tasks.append("normals")

    num_cols = 1 + 2 * len(tasks)
    fig, axes = plt.subplots(num_samples, num_cols, figsize=(3 * num_cols, 3 * num_samples))

    if num_samples == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Input"]
    for task in tasks:
        col_titles.extend([f"{task.title()} Pred", f"{task.title()} GT"])

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")

    for i in range(num_samples):
        col = 0

        # Input image
        img = denormalize_image(images[i])
        axes[i, col].imshow(img)
        axes[i, col].axis("off")
        col += 1

        # Segmentation
        if "segmentation" in predictions:
            pred_seg = predictions["segmentation"][i].cpu().argmax(dim=0).numpy()
            gt_seg = targets["segmentation"][i].cpu().numpy()

            axes[i, col].imshow(colorize_segmentation(pred_seg))
            axes[i, col].axis("off")
            col += 1

            axes[i, col].imshow(colorize_segmentation(gt_seg))
            axes[i, col].axis("off")
            col += 1

        # Depth
        if "depth" in predictions:
            pred_depth = predictions["depth"][i, 0].cpu().numpy()
            gt_depth = targets["depth"][i, 0].cpu().numpy()
            vmax = max(gt_depth.max(), 1.0)

            axes[i, col].imshow(colorize_depth(pred_depth, vmax=vmax))
            axes[i, col].axis("off")
            col += 1

            axes[i, col].imshow(colorize_depth(gt_depth, vmax=vmax))
            axes[i, col].axis("off")
            col += 1

        # Normals
        if "normals" in predictions:
            pred_normals = predictions["normals"][i].cpu().numpy()
            gt_normals = targets["normals"][i].cpu().numpy()

            axes[i, col].imshow(colorize_normals(pred_normals))
            axes[i, col].axis("off")
            col += 1

            axes[i, col].imshow(colorize_normals(gt_normals))
            axes[i, col].axis("off")
            col += 1

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved visualization to {save_path}")

    return fig


def create_training_plots(
    history: Dict[str, list],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot training curves: total loss, per-task losses, and task weights over time.

    Args:
        history: Dict mapping metric names to lists of values per epoch
        save_path: If set, save the figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Total Loss ---
    if "train_loss" in history:
        axes[0].plot(history["train_loss"], label="Train", linewidth=2)
    if "val_loss" in history:
        axes[0].plot(history["val_loss"], label="Val", linewidth=2)
    axes[0].set_title("Total Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # --- Per-Task Losses ---
    for key in history:
        if key.endswith("_loss") and key not in ["train_loss", "val_loss"]:
            axes[1].plot(history[key], label=key.replace("_loss", ""), linewidth=2)
    axes[1].set_title("Per-Task Losses", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # --- Task Weights (uncertainty weighting) ---
    has_weights = False
    for key in history:
        if key.endswith("_weight"):
            axes[2].plot(history[key], label=key.replace("_weight", ""), linewidth=2)
            has_weights = True
    if has_weights:
        axes[2].set_title("Learned Task Weights", fontweight="bold")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Weight (1/2σ²)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, "Fixed weights\n(no learned weights)", ha="center", va="center",
                     fontsize=12, transform=axes[2].transAxes)
        axes[2].set_title("Task Weights", fontweight="bold")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved training plots to {save_path}")

    return fig
