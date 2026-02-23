"""
Multi-Task Loss Functions
===========================
The key challenge in multi-task learning: how do you balance losses
across tasks that have different scales and units?

A naive sum (L_seg + L_depth + L_normals) doesn't work because:
  - Segmentation loss might be ~2.5 (cross-entropy)
  - Depth loss might be ~0.4 (L1 in meters)
  - Normal loss might be ~0.8 (cosine similarity)

The model would over-optimize the largest loss and neglect others.

Solutions implemented here:
  1. Fixed weights: Manual tuning (simple but fragile)
  2. Uncertainty weighting: Learns task weights automatically
     Based on "Multi-Task Learning Using Uncertainty to Weigh Losses
     for Scene Geometry and Semantics" (Kendall et al., CVPR 2018)

     Key idea: Each task has a learnable "log variance" parameter σ².
     The effective loss becomes: L_task / (2σ²) + log(σ)
     Tasks the model is uncertain about get DOWN-weighted automatically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class SegmentationLoss(nn.Module):
    """
    Cross-entropy loss for semantic segmentation.
    Supports optional class weights for imbalanced datasets.

    Ignores pixels with label = -1 (unlabeled regions).
    """

    def __init__(self, num_classes: int = 13, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=-1,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, H, W] class logits
            target: [B, H, W] integer class labels
        """
        # Handle size mismatch
        if pred.shape[2:] != target.shape[1:]:
            pred = F.interpolate(pred, size=target.shape[1:], mode="bilinear", align_corners=False)
        return self.criterion(pred, target.long())


class DepthLoss(nn.Module):
    """
    Scale-invariant depth loss.

    Combines L1 loss with a scale-invariant term that penalizes
    errors in relative depth relationships. This is better than
    pure L1 because getting the relative ordering of depths right
    is often more important than absolute accuracy.

    L = L1(pred, target) + λ * SI_term
    """

    def __init__(self, si_weight: float = 0.5):
        super().__init__()
        self.si_weight = si_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pred: [B, 1, H, W] predicted depth
            target: [B, 1, H, W] ground truth depth
            mask: [B, 1, H, W] valid pixel mask (1 = valid, 0 = ignore)
        """
        if pred.shape[2:] != target.shape[2:]:
            pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=False)

        if mask is None:
            mask = (target > 0).float()  # Ignore zero-depth pixels

        # Masked L1 loss
        diff = (pred - target).abs() * mask
        l1_loss = diff.sum() / (mask.sum() + 1e-8)

        # Scale-invariant term: penalizes inconsistent relative depths
        log_pred = torch.log(pred.clamp(min=1e-8)) * mask
        log_target = torch.log(target.clamp(min=1e-8)) * mask
        log_diff = (log_pred - log_target) * mask

        n = mask.sum() + 1e-8
        si_term = (log_diff ** 2).sum() / n - self.si_weight * (log_diff.sum() / n) ** 2

        return l1_loss + self.si_weight * si_term


class NormalsLoss(nn.Module):
    """
    Surface normal loss combining cosine similarity and L1.

    Cosine similarity: measures angular error between predicted and
    true normals (are they pointing in the same direction?)

    L1: penalizes component-wise differences (smooths predictions)
    """

    def __init__(self, cosine_weight: float = 1.0, l1_weight: float = 0.5):
        super().__init__()
        self.cosine_weight = cosine_weight
        self.l1_weight = l1_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pred: [B, 3, H, W] predicted unit normals
            target: [B, 3, H, W] ground truth unit normals
            mask: [B, 1, H, W] valid pixel mask
        """
        if pred.shape[2:] != target.shape[2:]:
            pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=False)
            pred = F.normalize(pred, p=2, dim=1)  # Re-normalize after interpolation

        if mask is None:
            # Valid normals have non-zero magnitude
            mask = (target.norm(dim=1, keepdim=True) > 0.5).float()

        # Cosine similarity loss: 1 - cos(pred, target)
        cosine_sim = (pred * target).sum(dim=1, keepdim=True) * mask
        cosine_loss = (1.0 - cosine_sim).sum() / (mask.sum() + 1e-8)

        # L1 loss on normal components
        l1_loss = ((pred - target).abs() * mask).sum() / (mask.sum() * 3 + 1e-8)

        return self.cosine_weight * cosine_loss + self.l1_weight * l1_loss


class MultiTaskLoss(nn.Module):
    """
    Combined multi-task loss with automatic balancing.

    Methods:
        "fixed": Weighted sum with manual weights
        "uncertainty": Learned task weights via homoscedastic uncertainty
                       (Kendall et al., 2018)

    Args:
        tasks: Dict of task configurations
        weighting: "fixed" or "uncertainty"
        fixed_weights: Manual weights per task (only for "fixed" mode)
    """

    def __init__(
        self,
        tasks: Dict[str, dict],
        weighting: str = "uncertainty",
        fixed_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.weighting = weighting

        # Individual task losses
        self.task_losses = nn.ModuleDict()
        if "segmentation" in tasks:
            self.task_losses["segmentation"] = SegmentationLoss(
                num_classes=tasks["segmentation"].get("num_classes", 13)
            )
        if "depth" in tasks:
            self.task_losses["depth"] = DepthLoss()
        if "normals" in tasks:
            self.task_losses["normals"] = NormalsLoss()

        # Uncertainty weights: learnable log(σ²) per task
        # Initialized to 0 → σ² = 1 → equal weighting initially
        if weighting == "uncertainty":
            self.log_vars = nn.ParameterDict({
                name: nn.Parameter(torch.zeros(1))
                for name in self.task_losses.keys()
            })

        # Fixed weights
        if fixed_weights is None:
            fixed_weights = {name: 1.0 for name in self.task_losses.keys()}
        self.fixed_weights = fixed_weights

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the combined multi-task loss.

        Args:
            predictions: Model outputs per task
            targets: Ground truth per task
            masks: Optional validity masks per task

        Returns:
            Dict with "total" loss and individual task losses + weights
        """
        if masks is None:
            masks = {}

        losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)

        for task_name, loss_fn in self.task_losses.items():
            if task_name not in predictions:
                continue

            # Compute raw task loss
            if task_name == "segmentation":
                task_loss = loss_fn(predictions[task_name], targets[task_name])
            else:
                task_loss = loss_fn(
                    predictions[task_name],
                    targets[task_name],
                    masks.get(task_name),
                )

            losses[f"{task_name}_loss"] = task_loss.detach()

            # Apply weighting strategy
            if self.weighting == "uncertainty":
                # Kendall et al.: L_task / (2σ²) + log(σ)
                # = L_task / (2 * exp(log_var)) + 0.5 * log_var
                log_var = self.log_vars[task_name]
                weighted = task_loss / (2 * torch.exp(log_var)) + 0.5 * log_var
                losses[f"{task_name}_weight"] = (1.0 / (2 * torch.exp(log_var))).detach()
            else:
                weighted = self.fixed_weights.get(task_name, 1.0) * task_loss
                losses[f"{task_name}_weight"] = torch.tensor(self.fixed_weights.get(task_name, 1.0))

            total_loss = total_loss + weighted

        losses["total"] = total_loss
        return losses


def build_loss(config: dict) -> MultiTaskLoss:
    """Factory function: build loss from config."""
    loss_cfg = config["loss"]
    tasks = {
        name: cfg if isinstance(cfg, dict) else {"enabled": cfg}
        for name, cfg in config["model"]["tasks"].items()
        if (isinstance(cfg, dict) and cfg.get("enabled", True)) or cfg is True
    }
    return MultiTaskLoss(
        tasks=tasks,
        weighting=loss_cfg["weighting"],
        fixed_weights=loss_cfg.get("fixed_weights"),
    )
