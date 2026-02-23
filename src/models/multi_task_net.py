"""
Multi-Task Perception Network
===============================
The full model: one shared encoder feeding three task-specific decoders.

Key design principle: The encoder learns a SHARED representation that
captures features useful across all tasks. This acts as an implicit
regularizer — the depth head forces the encoder to understand 3D geometry,
the segmentation head forces it to understand object boundaries, and the
normals head forces it to understand surface orientation. Together, they
produce a richer representation than any single-task model could.

Architecture:
    ┌──────────────┐
    │  Input Image  │
    └──────┬───────┘
           ▼
    ┌──────────────┐
    │   Shared      │  ← ResNet backbone (pretrained)
    │   Encoder     │     Extracts multi-scale features
    └──┬───┬───┬───┘
       │   │   │
       ▼   ▼   ▼
    ┌────┐┌────┐┌────┐
    │Seg ││Dep ││Norm│  ← Task-specific decoders
    │Head││Head││Head│     Each has ASPP + skip connections
    └──┬─┘└──┬─┘└──┬─┘
       │     │     │
       ▼     ▼     ▼
    [C,H,W][1,H,W][3,H,W]  ← Per-pixel predictions
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from .backbone import ResNetEncoder
from .decoders import SegmentationHead, DepthHead, NormalsHead


class MultiTaskNet(nn.Module):
    """
    Multi-Task Perception Network.

    A single forward pass through the shared encoder feeds all enabled
    task heads. This is much more efficient than running three separate
    models (3× less encoder computation, shared GPU memory).

    Args:
        backbone: ResNet variant for the encoder
        pretrained: Use ImageNet weights for the encoder
        decoder_channels: Channel dimensions for decoder stages
        num_classes: Number of segmentation classes
        max_depth: Maximum predicted depth value (meters)
        tasks: Dict of task_name → enabled (bool)
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        decoder_channels: list = [256, 128, 64],
        num_classes: int = 13,
        max_depth: float = 10.0,
        tasks: Optional[Dict[str, bool]] = None,
    ):
        super().__init__()

        if tasks is None:
            tasks = {"segmentation": True, "depth": True, "normals": True}

        self.task_names = [name for name, enabled in tasks.items() if enabled]
        assert len(self.task_names) > 0, "At least one task must be enabled"

        # Shared encoder
        self.encoder = ResNetEncoder(backbone, pretrained)
        enc_channels = self.encoder.get_channels()

        # Task-specific heads (only create enabled ones)
        self.heads = nn.ModuleDict()

        if tasks.get("segmentation", False):
            self.heads["segmentation"] = SegmentationHead(enc_channels, decoder_channels, num_classes)

        if tasks.get("depth", False):
            self.heads["depth"] = DepthHead(enc_channels, decoder_channels, max_depth)

        if tasks.get("normals", False):
            self.heads["normals"] = NormalsHead(enc_channels, decoder_channels)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass: encode once, decode per task.

        Args:
            x: Input image [B, 3, H, W]

        Returns:
            Dictionary of task predictions:
                "segmentation": [B, num_classes, H, W]
                "depth":        [B, 1, H, W]
                "normals":      [B, 3, H, W]
        """
        # Single shared forward pass through encoder
        features = self.encoder(x)

        # Each head independently decodes from shared features
        predictions = {}
        for task_name, head in self.heads.items():
            predictions[task_name] = head(features)

        return predictions

    def get_task_parameters(self) -> Dict[str, list]:
        """
        Get parameters grouped by component (useful for per-task learning rates).

        Returns:
            Dict with keys "encoder", "segmentation", "depth", "normals"
        """
        param_groups = {"encoder": list(self.encoder.parameters())}
        for task_name, head in self.heads.items():
            param_groups[task_name] = list(head.parameters())
        return param_groups

    def summary(self) -> str:
        """Print a human-readable model summary."""
        lines = ["=" * 60, "Multi-Task Perception Network", "=" * 60]

        total = 0
        enc_params = sum(p.numel() for p in self.encoder.parameters())
        total += enc_params
        lines.append(f"  Encoder:       {enc_params:>12,} params")

        for task_name, head in self.heads.items():
            head_params = sum(p.numel() for p in head.parameters())
            total += head_params
            lines.append(f"  {task_name:13s}: {head_params:>12,} params")

        lines.append("-" * 60)
        lines.append(f"  TOTAL:         {total:>12,} params")
        lines.append(f"  Active tasks:  {', '.join(self.task_names)}")
        lines.append("=" * 60)

        summary_text = "\n".join(lines)
        print(summary_text)
        return summary_text


def build_model(config: dict) -> MultiTaskNet:
    """
    Factory function: build a MultiTaskNet from a config dictionary.

    Args:
        config: Parsed YAML configuration dict

    Returns:
        Configured MultiTaskNet instance
    """
    model_cfg = config["model"]
    tasks = {
        name: task_cfg["enabled"] if isinstance(task_cfg, dict) else task_cfg
        for name, task_cfg in model_cfg["tasks"].items()
    }

    return MultiTaskNet(
        backbone=model_cfg["backbone"],
        pretrained=model_cfg["pretrained"],
        decoder_channels=model_cfg["decoder_channels"],
        num_classes=model_cfg["tasks"].get("segmentation", {}).get("num_classes", 13),
        tasks=tasks,
    )


if __name__ == "__main__":
    model = MultiTaskNet("resnet18", pretrained=False)
    model.summary()

    dummy = torch.randn(2, 3, 288, 384)
    preds = model(dummy)

    print("\nOutput shapes:")
    for task, tensor in preds.items():
        print(f"  {task}: {list(tensor.shape)}")
