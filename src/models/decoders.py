"""
Task-Specific Decoder Heads
=============================
Each head takes the shared encoder's multi-scale features and produces
a task-specific output at full resolution. The decoder architecture uses:

1. ASPP (Atrous Spatial Pyramid Pooling) — captures multi-scale context
   by applying dilated convolutions at different rates
2. Skip connections — fuse high-res spatial details from early encoder
   stages with semantic information from deep stages
3. Progressive upsampling — gradually increases resolution to avoid
   checkerboard artifacts

Tasks:
    Segmentation → [B, num_classes, H, W]  (per-pixel class logits)
    Depth        → [B, 1, H, W]            (per-pixel depth in meters)
    Normals      → [B, 3, H, W]            (per-pixel unit normal vectors)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling.

    Applies parallel dilated convolutions at different rates to capture
    context at multiple spatial scales. Think of it as looking at the
    same location through lenses of different zoom levels simultaneously.

    Args:
        in_channels: Input feature channels
        out_channels: Output channels for each branch (total output = out_channels)
        rates: Dilation rates for the parallel branches
    """

    def __init__(self, in_channels: int, out_channels: int, rates: List[int] = [6, 12, 18]):
        super().__init__()

        # Branch 1: 1×1 convolution (captures point-wise features)
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Branches 2-4: 3×3 dilated convolutions at different rates
        self.dilated_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])

        # Branch 5: Global average pooling (captures image-level context)
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Fuse all branches
        num_branches = 2 + len(rates)  # 1×1 + dilated branches + global pool
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * num_branches, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]

        features = [self.conv1x1(x)]
        features += [conv(x) for conv in self.dilated_convs]

        # Global pool branch needs upsampling back to spatial dims
        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=(h, w), mode="bilinear", align_corners=False)
        features.append(global_feat)

        return self.project(torch.cat(features, dim=1))


class DecoderBlock(nn.Module):
    """
    Single decoder upsampling block with optional skip connection.

    Upsamples features 2× and optionally fuses with encoder skip features
    for fine-grained spatial detail recovery.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()

        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # If skip connection exists, concatenate and reduce
        fuse_channels = in_channels + skip_channels
        self.conv = nn.Sequential(
            nn.Conv2d(fuse_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = self.upsample(x)

        if skip is not None:
            # Handle size mismatches from odd input dimensions
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class TaskDecoder(nn.Module):
    """
    Base decoder with ASPP and progressive upsampling.

    This is the shared decoder architecture; task-specific heads
    only differ in their final output layer.

    Args:
        encoder_channels: Channel counts from each encoder stage [C1, C2, C3, C4]
        decoder_channels: Channel counts for decoder stages [D1, D2, D3]
    """

    def __init__(self, encoder_channels: List[int], decoder_channels: List[int] = [256, 128, 64]):
        super().__init__()

        # ASPP operates on the deepest encoder features
        self.aspp = ASPP(encoder_channels[3], decoder_channels[0])

        # Progressive upsampling with skip connections from encoder
        self.decode3 = DecoderBlock(decoder_channels[0], encoder_channels[2], decoder_channels[0])
        self.decode2 = DecoderBlock(decoder_channels[0], encoder_channels[1], decoder_channels[1])
        self.decode1 = DecoderBlock(decoder_channels[1], encoder_channels[0], decoder_channels[2])

        # Final 2× upsample to reach original resolution (from H/4 to H)
        self.final_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)

        self.out_channels = decoder_channels[2]

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: Multi-scale encoder features dict

        Returns:
            Decoded features at original input resolution [B, D3, H, W]
        """
        x = self.aspp(features["scale_4"])             # [B, D1, H/32, W/32]
        x = self.decode3(x, features["scale_3"])       # [B, D1, H/16, W/16]
        x = self.decode2(x, features["scale_2"])       # [B, D2, H/8,  W/8 ]
        x = self.decode1(x, features["scale_1"])       # [B, D3, H/4,  W/4 ]
        x = self.final_upsample(x)                     # [B, D3, H,    W   ]
        return x


# ============================================================
# Task-Specific Output Heads
# ============================================================

class SegmentationHead(nn.Module):
    """
    Semantic Segmentation Head.

    Produces per-pixel class logits. During inference, take argmax
    to get the predicted class for each pixel.

    Output: [B, num_classes, H, W]
    """

    def __init__(self, encoder_channels: List[int], decoder_channels: List[int], num_classes: int = 13):
        super().__init__()
        self.decoder = TaskDecoder(encoder_channels, decoder_channels)
        self.classifier = nn.Conv2d(self.decoder.out_channels, num_classes, kernel_size=1)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.decoder(features)
        return self.classifier(x)


class DepthHead(nn.Module):
    """
    Monocular Depth Estimation Head.

    Produces per-pixel depth values. Uses sigmoid activation scaled
    to a maximum depth range, ensuring positive outputs.

    Output: [B, 1, H, W]  (depth in meters, range [0, max_depth])
    """

    def __init__(self, encoder_channels: List[int], decoder_channels: List[int], max_depth: float = 10.0):
        super().__init__()
        self.decoder = TaskDecoder(encoder_channels, decoder_channels)
        self.max_depth = max_depth

        self.regressor = nn.Sequential(
            nn.Conv2d(self.decoder.out_channels, 1, kernel_size=1),
            nn.Sigmoid(),  # Outputs in [0, 1], scaled to [0, max_depth]
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.decoder(features)
        return self.regressor(x) * self.max_depth


class NormalsHead(nn.Module):
    """
    Surface Normal Prediction Head.

    Produces per-pixel 3D unit normal vectors (x, y, z).
    Output is L2-normalized so each pixel's normal has magnitude 1.

    Output: [B, 3, H, W]  (unit normals, each pixel ||n|| = 1)
    """

    def __init__(self, encoder_channels: List[int], decoder_channels: List[int]):
        super().__init__()
        self.decoder = TaskDecoder(encoder_channels, decoder_channels)
        self.regressor = nn.Conv2d(self.decoder.out_channels, 3, kernel_size=1)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.decoder(features)
        normals = self.regressor(x)
        # L2 normalize so each pixel's normal vector has unit length
        return F.normalize(normals, p=2, dim=1)


if __name__ == "__main__":
    # Quick shape verification
    from backbone import ResNetEncoder

    encoder = ResNetEncoder("resnet18", pretrained=False)
    features = encoder(torch.randn(2, 3, 288, 384))
    channels = encoder.get_channels()
    dec_ch = [256, 128, 64]

    for name, Head in [("Segmentation", SegmentationHead), ("Depth", DepthHead), ("Normals", NormalsHead)]:
        if name == "Segmentation":
            head = Head(channels, dec_ch, num_classes=13)
        elif name == "Depth":
            head = Head(channels, dec_ch)
        else:
            head = Head(channels, dec_ch)

        out = head(features)
        params = sum(p.numel() for p in head.parameters())
        print(f"{name:15s} → output: {list(out.shape)}, params: {params:,}")
