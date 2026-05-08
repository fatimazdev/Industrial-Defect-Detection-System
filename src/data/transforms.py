"""
Image transformations and patching utilities for the defect detection system.

Provides:
- Standard normalization for ImageNet-pretrained models
- Image resizing to standard dimensions
- Patch extraction (non-overlapping) for PatchCore algorithm
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torch import Tensor

from src.config import config


def get_train_transforms(image_size: Optional[int] = None) -> T.Compose:
    """
    Get transformation pipeline for training (normal samples only).

    Args:
        image_size: Target image size. Defaults to config value.

    Returns:
        Composition of torchvision transforms.
    """
    if image_size is None:
        image_size = config.data.image_size

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=config.data.mean, std=config.data.std),
    ])


def get_test_transforms(image_size: Optional[int] = None) -> T.Compose:
    """
    Get transformation pipeline for inference.

    Identical to train transforms since no data augmentation is used
    for anomaly detection (we want to preserve the original distribution).

    Args:
        image_size: Target image size. Defaults to config value.

    Returns:
        Composition of torchvision transforms.
    """
    return get_train_transforms(image_size)


def extract_patches(
    image: Tensor,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
) -> Tensor:
    """
    Extract non-overlapping patches from a tensor image.

    This is a core operation for PatchCore: the image is divided into
    patches, and each patch is processed independently through the
    feature extractor.

    Args:
        image: Input tensor of shape (C, H, W).
        patch_size: Size of each square patch. Defaults to config value.
        stride: Stride between patches. Defaults to config value.

    Returns:
        Tensor of patches with shape (num_patches, C, patch_size, patch_size).
    """
    if patch_size is None:
        patch_size = config.data.patch_size
    if stride is None:
        stride = config.data.stride

    # Use torch's unfold to extract patches efficiently
    patches = image.unfold(1, patch_size, stride).unfold(2, patch_size, stride)
    # patches shape: (C, H_out, W_out, patch_size, patch_size)

    # Reshape to (num_patches, C, patch_size, patch_size)
    C = patches.shape[0]
    H_out = patches.shape[1]
    W_out = patches.shape[2]
    patches = patches.permute(1, 2, 0, 3, 4).contiguous()
    patches = patches.view(-1, C, patch_size, patch_size)

    return patches


def reconstruct_from_patches(
    patches: Tensor,
    image_size: int,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
) -> Tensor:
    """
    Reconstruct a 2D spatial map from patch-level features.

    Takes a flat array of patch features and arranges them back into
    a 2D grid corresponding to the original image layout.

    Args:
        patches: Tensor of shape (num_patches, feature_dim).
        image_size: Original image size (assumed square).
        patch_size: Size of each patch. Defaults to config value.
        stride: Stride between patches. Defaults to config value.

    Returns:
        Tensor of shape (H_grid, W_grid, feature_dim) representing
        the spatial feature map.
    """
    if patch_size is None:
        patch_size = config.data.patch_size
    if stride is None:
        stride = config.data.stride

    # Calculate grid dimensions
    grid_size = (image_size - patch_size) // stride + 1

    # Reshape patches back to 2D grid
    feature_dim = patches.shape[-1]
    spatial_map = patches.view(grid_size, grid_size, feature_dim)

    return spatial_map


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize a numpy image to [0, 1] range.

    Args:
        image: Input image as numpy array (H, W, C) in uint8 or float.

    Returns:
        Normalized image as float32 array in [0, 1].
    """
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    return image.astype(np.float32)


def denormalize_image(
    tensor: Tensor,
    mean: Optional[Tuple[float, ...]] = None,
    std: Optional[Tuple[float, ...]] = None,
) -> Tensor:
    """
    Denormalize a tensor image back to [0, 1] range for visualization.

    Args:
        tensor: Normalized image tensor.
        mean: Mean values used for normalization. Defaults to config.
        std: Std values used for normalization. Defaults to config.

    Returns:
        Denormalized tensor in [0, 1] range.
    """
    if mean is None:
        mean = config.data.mean
    if std is None:
        std = config.data.std

    mean_tensor = torch.tensor(mean).view(-1, 1, 1)
    std_tensor = torch.tensor(std).view(-1, 1, 1)

    return tensor * std_tensor + mean_tensor
