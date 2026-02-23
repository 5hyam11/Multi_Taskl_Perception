"""
Multi-Task Evaluation Metrics
===============================
Each task uses standard metrics from the literature:

Segmentation:
    - mIoU (Mean Intersection over Union): The gold standard for segmentation.
      IoU per class = TP / (TP + FP + FN), averaged over all classes.
    - Pixel Accuracy: % of correctly classified pixels (less informative)

Depth:
    - Abs Relative Error: |pred - gt| / gt, averaged over pixels
    - RMSE: Root Mean Squared Error
    - δ < 1.25: % of pixels where max(pred/gt, gt/pred) < 1.25

Surface Normals:
    - Mean Angular Error: Average angle between predicted and true normals
    - Within 11.25°/22.5°/30°: % of pixels within angular thresholds
"""

import torch
import numpy as np
from typing import Dict
from collections import defaultdict


class MultiTaskMetrics:
    """
    Accumulates and computes metrics across batches for all tasks.

    Usage:
        metrics = MultiTaskMetrics(num_classes=13)
        for batch in dataloader:
            predictions = model(batch["image"])
            metrics.update(predictions, batch)
        results = metrics.compute()
    """

    def __init__(self, num_classes: int = 13):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        """Clear all accumulated statistics."""
        # Segmentation
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.seg_correct = 0
        self.seg_total = 0

        # Depth
        self.depth_stats = defaultdict(float)
        self.depth_count = 0

        # Normals
        self.normal_errors = []

    @torch.no_grad()
    def update(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]):
        """
        Update metrics with a batch of predictions and targets.
        All inputs should be on CPU or will be moved to CPU.
        """
        if "segmentation" in predictions and "segmentation" in targets:
            self._update_segmentation(predictions["segmentation"], targets["segmentation"])

        if "depth" in predictions and "depth" in targets:
            self._update_depth(predictions["depth"], targets["depth"])

        if "normals" in predictions and "normals" in targets:
            self._update_normals(predictions["normals"], targets["normals"])

    def _update_segmentation(self, pred: torch.Tensor, target: torch.Tensor):
        """Update segmentation metrics."""
        pred = pred.cpu()
        target = target.cpu()

        # Get predicted classes
        pred_labels = pred.argmax(dim=1)  # [B, H, W]

        # Resize if needed
        if pred_labels.shape[1:] != target.shape[1:]:
            pred_labels = torch.nn.functional.interpolate(
                pred_labels.float().unsqueeze(1),
                size=target.shape[1:],
                mode="nearest",
            ).squeeze(1).long()

        # Filter valid pixels (ignore label -1)
        valid = target != -1

        pred_valid = pred_labels[valid].numpy()
        target_valid = target[valid].numpy()

        # Pixel accuracy
        self.seg_correct += (pred_valid == target_valid).sum()
        self.seg_total += valid.sum().item()

        # Confusion matrix for IoU
        for t, p in zip(target_valid.flat, pred_valid.flat):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                self.confusion_matrix[t, p] += 1

    def _update_depth(self, pred: torch.Tensor, target: torch.Tensor):
        """Update depth estimation metrics."""
        pred = pred.cpu().float()
        target = target.cpu().float()

        if pred.shape[2:] != target.shape[2:]:
            pred = torch.nn.functional.interpolate(
                pred, size=target.shape[2:], mode="bilinear", align_corners=False
            )

        # Valid mask: positive depth values
        mask = target > 0.001
        if mask.sum() == 0:
            return

        pred_valid = pred[mask]
        target_valid = target[mask]

        # Abs relative error
        abs_rel = (pred_valid - target_valid).abs() / target_valid.clamp(min=1e-8)
        self.depth_stats["abs_rel"] += abs_rel.sum().item()

        # RMSE (accumulate squared errors)
        self.depth_stats["squared_error"] += ((pred_valid - target_valid) ** 2).sum().item()

        # δ < 1.25 threshold
        ratio = torch.max(pred_valid / target_valid.clamp(min=1e-8),
                          target_valid / pred_valid.clamp(min=1e-8))
        self.depth_stats["delta_1.25"] += (ratio < 1.25).float().sum().item()
        self.depth_stats["delta_1.25^2"] += (ratio < 1.25**2).float().sum().item()

        self.depth_count += mask.sum().item()

    def _update_normals(self, pred: torch.Tensor, target: torch.Tensor):
        """Update surface normal metrics."""
        pred = pred.cpu().float()
        target = target.cpu().float()

        if pred.shape[2:] != target.shape[2:]:
            pred = torch.nn.functional.interpolate(
                pred, size=target.shape[2:], mode="bilinear", align_corners=False
            )
            pred = torch.nn.functional.normalize(pred, p=2, dim=1)

        # Valid mask
        mask = target.norm(dim=1, keepdim=True) > 0.5

        # Cosine similarity → angular error in degrees
        cos_sim = (pred * target).sum(dim=1, keepdim=True)
        cos_sim = cos_sim.clamp(-1.0, 1.0)
        angular_error = torch.acos(cos_sim) * (180.0 / np.pi)  # Radians → degrees

        errors = angular_error[mask.expand_as(angular_error)]
        if len(errors) > 0:
            self.normal_errors.append(errors.numpy())

    def compute(self) -> Dict[str, float]:
        """
        Compute all final metrics from accumulated statistics.

        Returns:
            Dictionary of metric_name → value
        """
        results = {}

        # --- Segmentation Metrics ---
        if self.seg_total > 0:
            # Pixel accuracy
            results["seg/pixel_acc"] = self.seg_correct / max(self.seg_total, 1)

            # mIoU
            iou_per_class = []
            for c in range(self.num_classes):
                tp = self.confusion_matrix[c, c]
                fp = self.confusion_matrix[:, c].sum() - tp
                fn = self.confusion_matrix[c, :].sum() - tp
                denom = tp + fp + fn
                if denom > 0:
                    iou_per_class.append(tp / denom)

            results["seg/mIoU"] = np.mean(iou_per_class) if iou_per_class else 0.0

        # --- Depth Metrics ---
        if self.depth_count > 0:
            results["depth/abs_rel"] = self.depth_stats["abs_rel"] / self.depth_count
            results["depth/rmse"] = np.sqrt(self.depth_stats["squared_error"] / self.depth_count)
            results["depth/delta_1.25"] = self.depth_stats["delta_1.25"] / self.depth_count
            results["depth/delta_1.25^2"] = self.depth_stats["delta_1.25^2"] / self.depth_count

        # --- Normal Metrics ---
        if self.normal_errors:
            all_errors = np.concatenate(self.normal_errors)
            results["normals/mean_error"] = np.mean(all_errors)
            results["normals/median_error"] = np.median(all_errors)
            results["normals/within_11.25"] = np.mean(all_errors < 11.25)
            results["normals/within_22.5"] = np.mean(all_errors < 22.5)
            results["normals/within_30"] = np.mean(all_errors < 30.0)

        return results

    def summary(self) -> str:
        """Pretty-print all metrics."""
        results = self.compute()
        lines = ["\n" + "=" * 50, "  Evaluation Results", "=" * 50]

        for section in ["seg", "depth", "normals"]:
            section_metrics = {k: v for k, v in results.items() if k.startswith(section)}
            if section_metrics:
                lines.append(f"\n  {section.upper()}:")
                for key, val in section_metrics.items():
                    name = key.split("/")[1]
                    if "acc" in name or "iou" in name.lower() or "delta" in name or "within" in name:
                        lines.append(f"    {name:20s}: {val:.4f}  ({val*100:.1f}%)")
                    else:
                        lines.append(f"    {name:20s}: {val:.4f}")

        lines.append("=" * 50)
        text = "\n".join(lines)
        print(text)
        return text
