"""
ResNet-18 backbone for feature extraction in PatchCore.

Extracts intermediate feature representations from a pre-trained ResNet-18.
Uses features from layers 2 and 3 which capture both fine-grained textures
and semantic patterns, providing a good balance for anomaly detection.

Also provides a SimpleCNN fallback that works without any pretrained weights,
useful when network access is unavailable or for quick testing.
"""

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as models

from src.config import config


class SimpleCNN(nn.Module):
    """
    A lightweight CNN feature extractor that works without pretrained weights.

    This is a fallback option when ResNet-18 weights cannot be downloaded.
    It uses randomly initialized convolutional layers to extract features
    at multiple scales, similar to how ResNet-18's layer2 and layer3 work.

    Architecture:
        - 3 convolutional blocks with increasing channels (32 -> 64 -> 128)
        - Each block: Conv2d + BatchNorm + ReLU + MaxPool
        - Outputs features at 2 scales (after block2 and block3)

    Attributes:
        block1: First conv block (3 -> 32 channels)
        block2: Second conv block (32 -> 64 channels)
        block3: Third conv block (64 -> 128 channels)
        feature_dims: Dictionary mapping layer names to feature dimensions.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.feature_dims: Dict[str, int] = {
            "layer2": 64,   # After block2
            "layer3": 128,  # After block3
        }

        # Block 1: 3 -> 32 channels, preserves spatial size
        self.block1 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)),
            ("bn1", nn.BatchNorm2d(32)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)),
            ("bn2", nn.BatchNorm2d(32)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool1", nn.MaxPool2d(kernel_size=2, stride=2)),  # H,W -> H/2, W/2
        ]))

        # Block 2: 32 -> 64 channels, output: H/4, W/4
        self.block2 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)),
            ("bn1", nn.BatchNorm2d(64)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)),
            ("bn2", nn.BatchNorm2d(64)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool2", nn.MaxPool2d(kernel_size=2, stride=2)),  # H,W -> H/4, W/4
        ]))

        # Block 3: 64 -> 128 channels, output: H/8, W/8
        self.block3 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)),
            ("bn1", nn.BatchNorm2d(128)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)),
            ("bn2", nn.BatchNorm2d(128)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool3", nn.MaxPool2d(kernel_size=2, stride=2)),  # H,W -> H/8, W/8
        ]))

        # Set to eval mode and freeze by default
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass, extracting features at 2 scales.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Dictionary with 'layer2' (64ch, H/4, W/4) and 'layer3' (128ch, H/8, W/8).
        """
        features = {}

        # Block 1: 3 -> 32, H/2, W/2
        x = self.block1(x)

        # Block 2: 32 -> 64, H/4, W/4 -> "layer2"
        x = self.block2(x)
        features["layer2"] = x

        # Block 3: 64 -> 128, H/8, W/8 -> "layer3"
        x = self.block3(x)
        features["layer3"] = x

        return features

    def get_feature_dim(self, layer_name: str) -> int:
        """Get the feature dimension for a given layer."""
        return self.feature_dims.get(layer_name, 0)

    def get_total_feature_dim(self) -> int:
        """Get the total feature dimension across all output layers."""
        return sum(self.feature_dims.get(layer, 0) for layer in ["layer2", "layer3"])


class ResNetFeatureExtractor(nn.Module):
    """
    ResNet-18 feature extractor that outputs intermediate layer features.

    This is the backbone of the PatchCore algorithm. It uses a pre-trained
    ResNet-18 and extracts features from specified intermediate layers
    (default: layer2 and layer3) rather than the final classification layer.

    Attributes:
        backbone: The underlying ResNet-18 model.
        output_layers: Names of layers to extract features from.
        feature_dims: Dictionary mapping layer names to feature dimensions.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        output_layers: Optional[List[str]] = None,
    ):
        """
        Initialize the feature extractor.

        Args:
            backbone_name: Name of the backbone architecture.
            pretrained: Whether to use ImageNet pre-trained weights.
            output_layers: List of layer names to extract features from.
                          Defaults to ['layer2', 'layer3'].
        """
        super().__init__()

        if output_layers is None:
            output_layers = config.model.output_layers

        self.output_layers = output_layers
        self.feature_dims: Dict[str, int] = {}

        # Load pre-trained ResNet-18
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        # Remove the final classification layers (avgpool + fc)
        # We only need up to layer3 for feature extraction
        self.backbone = nn.Sequential(OrderedDict([
            ("conv1", self.backbone.conv1),
            ("bn1", self.backbone.bn1),
            ("relu", self.backbone.relu),
            ("maxpool", self.backbone.maxpool),
            ("layer1", self.backbone.layer1),
            ("layer2", self.backbone.layer2),
            ("layer3", self.backbone.layer3),
        ]))

        # Set feature dimensions
        # ResNet-18: layer1=64, layer2=128, layer3=256 channels
        self.feature_dims = {
            "layer1": 64,
            "layer2": 128,
            "layer3": 256,
        }

        # Set model to evaluation mode by default
        self.eval()

        # Freeze all parameters (no fine-tuning needed for PatchCore)
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the backbone, extracting intermediate features.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Dictionary mapping layer names to their feature tensors.
            Each feature tensor has shape (B, C, H_out, W_out).
        """
        features = {}

        # Track intermediate outputs
        for name, module in self.backbone._modules.items():
            x = module(x)
            if name in self.output_layers:
                features[name] = x

        return features

    def get_feature_dim(self, layer_name: str) -> int:
        """
        Get the feature dimension (number of channels) for a given layer.

        Args:
            layer_name: Name of the layer.

        Returns:
            Number of channels in the layer's output.
        """
        return self.feature_dims.get(layer_name, 0)

    def get_total_feature_dim(self) -> int:
        """
        Get the total feature dimension across all output layers.

        Args:
            Sum of channels from all output layers.
        """
        return sum(self.feature_dims.get(layer, 0) for layer in self.output_layers)


def create_backbone(
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Create and configure the backbone feature extractor.

    Uses the backbone_mode from config:
        - "pretrained": Use ResNet-18 with ImageNet weights (requires download)
        - "simple": Use SimpleCNN (no weights needed, works offline)
        - "auto": Try pretrained ResNet-18, fallback to SimpleCNN on failure

    Args:
        device: Device to place the model on. Defaults to config value.

    Returns:
        Configured feature extractor (ResNetFeatureExtractor or SimpleCNN).
    """
    if device is None:
        device = torch.device(
            config.model.device if torch.cuda.is_available() else "cpu"
        )

    mode = config.model.backbone_mode

    if mode == "simple":
        print("[Backbone] Using SimpleCNN (no pretrained weights needed)")
        backbone = SimpleCNN()
        backbone = backbone.to(device)
        return backbone

    if mode == "pretrained":
        print("[Backbone] Using ResNet-18 with ImageNet weights")
        backbone = ResNetFeatureExtractor(
            backbone_name=config.model.backbone_name,
            pretrained=True,
            output_layers=config.model.output_layers,
        )
        backbone = backbone.to(device)
        return backbone

    # mode == "auto": try pretrained, fallback to simple
    try:
        print("[Backbone] Attempting to load ResNet-18 with ImageNet weights...")
        backbone = ResNetFeatureExtractor(
            backbone_name=config.model.backbone_name,
            pretrained=True,
            output_layers=config.model.output_layers,
        )
        backbone = backbone.to(device)
        # Do a dummy forward pass to verify the model works
        dummy = torch.zeros(1, 3, 64, 64).to(device)
        _ = backbone(dummy)
        print("[Backbone] ResNet-18 loaded successfully")
        return backbone
    except Exception as e:
        print(f"[Backbone] Failed to load ResNet-18: {e}")
        print("[Backbone] Falling back to SimpleCNN (no pretrained weights needed)")
        backbone = SimpleCNN()
        backbone = backbone.to(device)
        return backbone
