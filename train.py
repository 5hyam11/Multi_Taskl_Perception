#!/usr/bin/env python3
"""
Training Script — Multi-Task Perception Network
==================================================
Full training pipeline with:
  - Configurable multi-task loss balancing
  - Cosine/step learning rate scheduling
  - Gradient clipping
  - Automatic checkpointing & resume
  - TensorBoard logging
  - Periodic evaluation & visualization

Usage:
    # Train on synthetic data (no downloads needed):
    python train.py --config configs/default.yaml --synthetic

    # Train on NYUv2 (after downloading the dataset):
    python train.py --config configs/default.yaml

    # Resume from checkpoint:
    python train.py --config configs/default.yaml --resume checkpoints/epoch_50.pth
"""

import argparse
import os
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from collections import defaultdict

# Project imports
from src.models.multi_task_net import MultiTaskNet, build_model
from src.losses.multi_task_loss import MultiTaskLoss, build_loss
from src.data.dataset import build_dataloaders
from src.data.transforms import MultiTaskTransform
from src.data.dataset import SyntheticMultiTaskDataset
from src.utils.metrics import MultiTaskMetrics
from src.utils.visualization import visualize_predictions, create_training_plots


def setup_device(config: dict) -> torch.device:
    """Configure compute device."""
    device_str = config.get("device", "auto")
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    return device


def setup_optimizer(model: nn.Module, loss_fn: MultiTaskLoss, config: dict):
    """
    Create optimizer with optional per-component learning rates.
    Loss parameters (uncertainty weights) are also optimized.
    """
    train_cfg = config["training"]
    params = list(model.parameters()) + list(loss_fn.parameters())

    if train_cfg["optimizer"] == "adam":
        optimizer = torch.optim.Adam(
            params,
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )
    elif train_cfg["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=train_cfg["learning_rate"],
            momentum=0.9,
            weight_decay=train_cfg["weight_decay"],
        )
    else:
        raise ValueError(f"Unknown optimizer: {train_cfg['optimizer']}")

    return optimizer


def setup_scheduler(optimizer, config: dict):
    """Create learning rate scheduler."""
    train_cfg = config["training"]
    sched_type = train_cfg.get("scheduler", "cosine")

    if sched_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_cfg["epochs"], eta_min=1e-6
        )
    elif sched_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=train_cfg.get("step_lr_every", 30),
            gamma=train_cfg.get("step_lr_decay", 0.5),
        )
    else:
        return None


def train_one_epoch(
    model: nn.Module,
    loss_fn: MultiTaskLoss,
    train_loader,
    optimizer,
    device: torch.device,
    config: dict,
    epoch: int,
) -> dict:
    """
    Run one training epoch.

    Returns:
        Dict of average losses for this epoch
    """
    model.train()
    loss_fn.train()

    epoch_losses = defaultdict(float)
    num_batches = 0
    print_every = config["logging"]["print_every"]

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        images = batch["image"].to(device)
        targets = {k: v.to(device) for k, v in batch.items() if k != "image"}

        # Forward pass
        predictions = model(images)

        # Compute multi-task loss
        losses = loss_fn(predictions, targets)
        total_loss = losses["total"]

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping (prevents exploding gradients)
        grad_clip = config["training"].get("gradient_clip", 0)
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        # Accumulate losses
        for k, v in losses.items():
            epoch_losses[k] += v.item() if isinstance(v, torch.Tensor) else v
        num_batches += 1

        # Update progress bar
        pbar.set_postfix(loss=f"{total_loss.item():.4f}")

    # Average over epoch
    avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
    return avg_losses


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loss_fn: MultiTaskLoss,
    test_loader,
    device: torch.device,
    config: dict,
    epoch: int,
    save_vis: bool = True,
) -> dict:
    """
    Run evaluation on the test set.

    Returns:
        Dict with losses and metrics
    """
    model.eval()
    loss_fn.eval()

    metrics = MultiTaskMetrics(
        num_classes=config["model"]["tasks"].get("segmentation", {}).get("num_classes", 13)
    )
    epoch_losses = defaultdict(float)
    num_batches = 0
    vis_saved = False

    for batch in tqdm(test_loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device)
        targets = {k: v.to(device) for k, v in batch.items() if k != "image"}

        predictions = model(images)
        losses = loss_fn(predictions, targets)

        for k, v in losses.items():
            epoch_losses[k] += v.item() if isinstance(v, torch.Tensor) else v
        num_batches += 1

        # Update metrics
        metrics.update(predictions, targets)

        # Save visualization for first batch
        if save_vis and not vis_saved:
            vis_path = os.path.join(
                config["training"]["checkpoint_dir"],
                "visualizations",
                f"epoch_{epoch+1:03d}.png",
            )
            visualize_predictions(images, predictions, targets, num_samples=4, save_path=vis_path)
            plt_fig = visualize_predictions(images, predictions, targets, num_samples=4)
            import matplotlib.pyplot as plt
            plt.close(plt_fig)
            vis_saved = True

    # Compute final metrics
    avg_losses = {k: v / max(num_batches, 1) for k, v in epoch_losses.items()}
    metric_results = metrics.compute()

    return {**avg_losses, **metric_results}


def save_checkpoint(
    model: nn.Module,
    loss_fn: MultiTaskLoss,
    optimizer,
    scheduler,
    epoch: int,
    results: dict,
    config: dict,
    filepath: str,
):
    """Save a training checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "loss_state_dict": loss_fn.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "results": results,
        "config": config,
    }
    torch.save(checkpoint, filepath)
    print(f"  💾 Saved checkpoint: {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Train Multi-Task Perception Network")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic dataset (no downloads)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides
    if args.synthetic:
        config["data"]["dataset"] = "synthetic"
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr

    # Setup
    torch.manual_seed(config.get("seed", 42))
    device = setup_device(config)

    print("=" * 60)
    print("  Multi-Task Perception Network — Training")
    print("=" * 60)
    print(f"  Device:    {device}")
    print(f"  Dataset:   {config['data']['dataset']}")
    print(f"  Backbone:  {config['model']['backbone']}")
    print(f"  Epochs:    {config['training']['epochs']}")
    print(f"  Batch:     {config['training']['batch_size']}")
    print(f"  LR:        {config['training']['learning_rate']}")
    print(f"  Loss:      {config['loss']['weighting']} weighting")
    print("=" * 60)

    # Build components
    model = build_model(config).to(device)
    model.summary()

    loss_fn = build_loss(config).to(device)
    optimizer = setup_optimizer(model, loss_fn, config)
    scheduler = setup_scheduler(optimizer, config)
    train_loader, test_loader = build_dataloaders(config)

    # TensorBoard
    writer = None
    if config["logging"]["tensorboard"]:
        writer = SummaryWriter(config["logging"]["log_dir"])

    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        print(f"\nResuming from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        loss_fn.load_state_dict(checkpoint["loss_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"  Resumed at epoch {start_epoch}")

    # Training history for plots
    history = defaultdict(list)
    best_metric = float("inf")  # Track best total val loss

    # ============================================================
    # Training Loop
    # ============================================================
    print("\n🚀 Starting training...\n")

    for epoch in range(start_epoch, config["training"]["epochs"]):
        t0 = time.time()

        # --- Train ---
        train_losses = train_one_epoch(model, loss_fn, train_loader, optimizer, device, config, epoch)

        # --- Evaluate ---
        val_results = evaluate(model, loss_fn, test_loader, device, config, epoch)

        # --- Update LR ---
        if scheduler:
            scheduler.step()

        elapsed = time.time() - t0

        # --- Logging ---
        print(f"\nEpoch {epoch+1}/{config['training']['epochs']} ({elapsed:.1f}s)")
        print(f"  Train Loss: {train_losses['total']:.4f}")
        print(f"  Val Loss:   {val_results['total']:.4f}")

        for task in ["segmentation", "depth", "normals"]:
            loss_key = f"{task}_loss"
            weight_key = f"{task}_weight"
            if loss_key in train_losses:
                line = f"    {task:13s}: loss={train_losses[loss_key]:.4f}"
                if weight_key in train_losses:
                    line += f"  weight={train_losses[weight_key]:.4f}"
                print(line)

        # Print key metrics
        for key in ["seg/mIoU", "depth/abs_rel", "normals/mean_error"]:
            if key in val_results:
                print(f"    {key}: {val_results[key]:.4f}")

        # History
        history["train_loss"].append(train_losses["total"])
        history["val_loss"].append(val_results["total"])
        for key in train_losses:
            if key != "total":
                history[key].append(train_losses[key])

        # TensorBoard
        if writer:
            writer.add_scalar("loss/train_total", train_losses["total"], epoch)
            writer.add_scalar("loss/val_total", val_results["total"], epoch)
            for key, val in val_results.items():
                if isinstance(val, (int, float)):
                    writer.add_scalar(f"val/{key}", val, epoch)
            for key in train_losses:
                if key != "total":
                    writer.add_scalar(f"train/{key}", train_losses[key], epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        # --- Checkpointing ---
        ckpt_dir = config["training"]["checkpoint_dir"]

        # Save best model
        if val_results["total"] < best_metric:
            best_metric = val_results["total"]
            save_checkpoint(model, loss_fn, optimizer, scheduler, epoch, val_results,
                            config, os.path.join(ckpt_dir, "best.pth"))

        # Save periodic checkpoints
        if (epoch + 1) % config["training"]["save_every"] == 0:
            save_checkpoint(model, loss_fn, optimizer, scheduler, epoch, val_results,
                            config, os.path.join(ckpt_dir, f"epoch_{epoch+1:03d}.pth"))

    # --- Final ---
    save_checkpoint(model, loss_fn, optimizer, scheduler, epoch, val_results,
                    config, os.path.join(ckpt_dir, "final.pth"))

    # Save training curves
    create_training_plots(dict(history), save_path=os.path.join(ckpt_dir, "training_curves.png"))

    if writer:
        writer.close()

    print("\n✅ Training complete!")
    print(f"   Best val loss: {best_metric:.4f}")
    print(f"   Checkpoints:   {ckpt_dir}/")


if __name__ == "__main__":
    main()
