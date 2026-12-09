"""Exercise 3: convolutional networks on 224x224 RGB spots.

Custom architectures (VGG-style and depthwise-separable) and fine-tuned pretrained ones.
"""
import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights,
    efficientnet_b0,
    mobilenet_v3_small,
)

from .base import ParkingModel


class VGGBlock(nn.Module):
    """Two 3x3 conv + BN + ReLU, then 2x2 max pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.block(x)


class CustomVGG(ParkingModel):
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            VGGBlock(in_channels, 32),
            VGGBlock(32, 64),
            VGGBlock(64, 128),
            VGGBlock(128, 256),
            VGGBlock(256, 512),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise 3x3 conv (per channel) + pointwise 1x1 conv (mix channels)."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=stride, padding=1,
            groups=in_channels, bias=False,
        )
        self.depthwise_bn = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.depthwise_bn(self.depthwise(x)))
        return self.relu(self.bn(self.pointwise(x)))


class CustomDepthwiseCNN(ParkingModel):
    """Small MobileNet-style network."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            DepthwiseSeparableBlock(16, 32, stride=2),
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 128, stride=2),
            DepthwiseSeparableBlock(128, 128, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class FinetunedMobileNetV3(ParkingModel):
    """ImageNet MobileNetV3-Small, last 4 feature blocks + new head trainable."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.base = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )

        # Freeze all feature blocks except the last 4
        blocks = list(self.base.features)
        for i, block in enumerate(blocks):
            for param in block.parameters():
                param.requires_grad = i >= len(blocks) - 4

        in_features = self.base.classifier[0].in_features
        self.base.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.base(x)


class FinetunedEfficientNetB0(ParkingModel):
    """ImageNet EfficientNet-B0, last 4 feature blocks + new head trainable."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.base = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )

        # Freeze all feature blocks except the last 4
        blocks = list(self.base.features)
        for i, block in enumerate(blocks):
            for param in block.parameters():
                param.requires_grad = i >= len(blocks) - 4

        in_features = self.base.classifier[1].in_features
        self.base.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.base(x)
