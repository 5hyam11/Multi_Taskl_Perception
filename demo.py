#!/usr/bin/env python3
"""
Demo Script — Run inference on any image
==========================================
Load a trained model and visualize predictions on your own images.

Usage:
    python demo.py --checkpoint checkpoints/best.pth --image path/to/photo.jpg
    python demo.py --checkpoint checkpoints/best.pth --image-dir path/to/folder/
"""

import argparse
import os
import glob
import yaml
import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt

from src.models.multi_task_net import build_model
from src.utils.visualization import (
    colorize_segmentation, colorize_depth, colorize_normals,
    CLASS_NAMES,
)


def preprocess_image(image_path: str, image_size=(288, 384)) -> tuple:
    """Load and preprocess an image for the model."""
    img = Image.open(image_path).convert("RGB")
    original = np.array(img)

    # Convert to tensor and resize
    tensor = TF.to_tensor(img)
    tensor = TF.resize(tensor, image_size, antialias=True)

    # ImageNet normalization
    tensor = TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    return tensor.unsqueeze(0), original  # Add batch dim


def run_inference(model, image_tensor, device):
    """Run the model and return predictions."""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        predictions = model(image_tensor)
    return {k: v.cpu() for k, v in predictions.items()}


def visualize_demo(original, predictions, save_path=None):
    """Create a nice visualization of predictions on a single image."""
    num_tasks = len(predictions)
    fig, axes = plt.subplots(1, 1 + num_tasks, figsize=(5 * (1 + num_tasks), 5))

    # Original image
    axes[0].imshow(original)
    axes[0].set_title("Input Image", fontsize=14, fontweight="bold")
    axes[0].axis("off")

    col = 1

    if "segmentation" in predictions:
        seg = predictions["segmentation"][0].argmax(dim=0).numpy()
        axes[col].imshow(colorize_segmentation(seg))
        axes[col].set_title("Segmentation", fontsize=14, fontweight="bold")
        axes[col].axis("off")

        # Print detected classes
        unique_classes = np.unique(seg)
        detected = [CLASS_NAMES[c] for c in unique_classes if c < len(CLASS_NAMES)]
        print(f"  Detected classes: {', '.join(detected)}")
        col += 1

    if "depth" in predictions:
        depth = predictions["depth"][0, 0].numpy()
        axes[col].imshow(colorize_depth(depth, vmax=depth.max()))
        axes[col].set_title(f"Depth (range: {depth.min():.1f}-{depth.max():.1f}m)",
                            fontsize=14, fontweight="bold")
        axes[col].axis("off")
        col += 1

    if "normals" in predictions:
        normals = predictions["normals"][0].numpy()
        axes[col].imshow(colorize_normals(normals))
        axes[col].set_title("Surface Normals", fontsize=14, fontweight="bold")
        axes[col].axis("off")
        col += 1

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")

    plt.close(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Demo: Multi-Task Perception on your images")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image")
    parser.add_argument("--image-dir", type=str, default=None, help="Path to directory of images")
    parser.add_argument("--output-dir", type=str, default="demo_output", help="Where to save results")
    parser.add_argument("--image-size", type=int, nargs=2, default=[288, 384], help="Model input size [H W]")
    args = parser.parse_args()

    assert args.image or args.image_dir, "Provide --image or --image-dir"

    # Load model
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded ({total_params:,} parameters) on {device}")

    # Collect images
    image_paths = []
    if args.image:
        image_paths.append(args.image)
    if args.image_dir:
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
            image_paths.extend(glob.glob(os.path.join(args.image_dir, ext)))

    print(f"\nProcessing {len(image_paths)} image(s)...\n")
    os.makedirs(args.output_dir, exist_ok=True)

    for path in image_paths:
        print(f"📸 {os.path.basename(path)}")

        image_tensor, original = preprocess_image(path, tuple(args.image_size))
        predictions = run_inference(model, image_tensor, device)

        save_name = os.path.splitext(os.path.basename(path))[0] + "_predictions.png"
        save_path = os.path.join(args.output_dir, save_name)
        visualize_demo(original, predictions, save_path)

    print(f"\n✅ Done! Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
