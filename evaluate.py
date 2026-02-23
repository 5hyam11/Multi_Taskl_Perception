#!/usr/bin/env python3
"""
Evaluation Script — Multi-Task Perception Network
====================================================
Load a trained checkpoint and run full evaluation on the test set.

Usage:
    python evaluate.py --checkpoint checkpoints/best.pth --synthetic
    python evaluate.py --checkpoint checkpoints/best.pth --config configs/default.yaml
"""

import argparse
import yaml
import torch
from src.models.multi_task_net import build_model
from src.losses.multi_task_loss import build_loss
from src.data.dataset import build_dataloaders
from src.utils.metrics import MultiTaskMetrics
from src.utils.visualization import visualize_predictions
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


def main():
    parser = argparse.ArgumentParser(description="Evaluate Multi-Task Perception Network")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default=None, help="Config YAML (uses checkpoint's config if omitted)")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic dataset")
    parser.add_argument("--num-vis", type=int, default=8, help="Number of samples to visualize")
    parser.add_argument("--output-dir", type=str, default="eval_output", help="Output directory")
    args = parser.parse_args()

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    # Config: from CLI or from checkpoint
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = checkpoint["config"]

    if args.synthetic:
        config["data"]["dataset"] = "synthetic"

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model & load weights
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.summary()

    loss_fn = build_loss(config).to(device)
    if "loss_state_dict" in checkpoint:
        loss_fn.load_state_dict(checkpoint["loss_state_dict"])
    loss_fn.eval()

    # Data
    _, test_loader = build_dataloaders(config)

    # Evaluate
    print("\nRunning evaluation...")
    metrics = MultiTaskMetrics(
        num_classes=config["model"]["tasks"].get("segmentation", {}).get("num_classes", 13)
    )

    all_vis_images = []
    all_vis_preds = {}
    all_vis_targets = {}

    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch["image"].to(device)
            targets = {k: v.to(device) for k, v in batch.items() if k != "image"}

            predictions = model(images)
            metrics.update(predictions, targets)

            # Collect samples for visualization
            if len(all_vis_images) * images.shape[0] < args.num_vis:
                all_vis_images.append(images.cpu())
                for k, v in predictions.items():
                    all_vis_preds.setdefault(k, []).append(v.cpu())
                for k, v in targets.items():
                    all_vis_targets.setdefault(k, []).append(v.cpu())

    # Print results
    metrics.summary()

    # Save visualizations
    os.makedirs(args.output_dir, exist_ok=True)

    vis_images = torch.cat(all_vis_images)[:args.num_vis]
    vis_preds = {k: torch.cat(v)[:args.num_vis] for k, v in all_vis_preds.items()}
    vis_targets = {k: torch.cat(v)[:args.num_vis] for k, v in all_vis_targets.items()}

    fig = visualize_predictions(
        vis_images, vis_preds, vis_targets,
        num_samples=args.num_vis,
        save_path=os.path.join(args.output_dir, "evaluation_results.png"),
    )
    plt.close(fig)

    # Save metrics to file
    results = metrics.compute()
    results_path = os.path.join(args.output_dir, "metrics.txt")
    with open(results_path, "w") as f:
        for key, val in sorted(results.items()):
            f.write(f"{key}: {val:.6f}\n")
    print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
