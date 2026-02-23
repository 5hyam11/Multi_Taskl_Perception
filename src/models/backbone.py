"""
Shared Backbone Encoder
========================
Extracts multi-scale features from an input image using a pretrained ResNet.
All task heads share this encoder, which is the key insight of multi-task learning:
a shared representation forces the model to learn features useful for ALL tasks,
leading to better generalization and efficiency.

Architecture:
    Input Image → [ResNet Stages 1-4] → Multi-scale feature maps
    Each stage doubles channels and halves spatial resolution:
        Stage 1: H/4  × W/4  ×  64  (low-level: edges, textures)
        Stage 2: H/8  × W/8  × 128  (mid-level: parts, patterns)
        Stage 3: H/16 × W/16 × 256  (high-level: object parts)
        Stage 4: H/32 × W/32 × 512  (semantic: object identity)
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List


# Channel counts for each ResNet variant's 4 stages
RESNET_CHANNELS = {
    "resnet18": [64, 128, 256, 512],
    "resnet34": [64, 128, 256, 512],
    "resnet50": [256, 512, 1024, 2048],
}


class ResNetEncoder(nn.Module):
    """
    Multi-scale feature extractor based on ResNet.

    Returns features at 4 scales (1/4, 1/8, 1/16, 1/32 of input resolution).
    These skip connections allow decoders to use both fine-grained spatial
    details and high-level semantic information.

    Args:
        backbone: ResNet variant name ("resnet18", "resnet34", "resnet50")
        pretrained: Whether to use ImageNet-pretrained weights
    """

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()

        if backbone not in RESNET_CHANNELS:
            raise ValueError(f"Unsupported backbone: {backbone}. Choose from {list(RESNET_CHANNELS.keys())}")

        self.channels = RESNET_CHANNELS[backbone]

        # Load pretrained ResNet and decompose into stages
        weights = "IMAGENET1K_V1" if pretrained else None
        resnet = getattr(models, backbone)(weights=weights)

        # Initial convolution: 3 channels → 64, with stride 2 + maxpool
        # This quickly reduces spatial resolution by 4× before the heavy layers
        self.initial = nn.Sequential(
            resnet.conv1,       # 7×7 conv, stride 2 → H/2
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,     # 3×3 maxpool, stride 2 → H/4
        )

        # Four residual stages — each contains multiple residual blocks
        self.stage1 = resnet.layer1   # H/4  → H/4   (no downsampling)
        self.stage2 = resnet.layer2   # H/4  → H/8
        self.stage3 = resnet.layer3   # H/8  → H/16
        self.stage4 = resnet.layer4   # H/16 → H/32

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features.

        Args:
            x: Input image tensor [B, 3, H, W]

        Returns:
            Dictionary of features at each scale:
                "scale_1": [B, C1, H/4,  W/4 ]
                "scale_2": [B, C2, H/8,  W/8 ]
                "scale_3": [B, C3, H/16, W/16]
                "scale_4": [B, C4, H/32, W/32]
        """
        x = self.initial(x)

        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)

        return {
            "scale_1": s1,
            "scale_2": s2,
            "scale_3": s3,
            "scale_4": s4,
        }

    def get_channels(self) -> List[int]:
        """Return the number of output channels at each scale."""
        return self.channels


if __name__ == "__main__":
    # Quick test
    encoder = ResNetEncoder("resnet18", pretrained=False)
    dummy = torch.randn(2, 3, 288, 384)
    features = encoder(dummy)

    print("Encoder output shapes:")
    for name, feat in features.items():
        print(f"  {name}: {list(feat.shape)}")

    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"\nTotal encoder parameters: {total_params:,}")
