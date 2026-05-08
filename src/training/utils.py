"""
Training utilities for the defect detection system.

Provides helper functions for setting up training runs,
managing device configuration, and logging.
"""

import os
import random
from typing import Optional, Tuple

import numpy as np
import torch

from src.config import config


def set_seed(seed: Optional[int] = None) -> None:
    """
    Set random seeds for reproducibility across all frameworks.

    Args:
        seed: Random seed. Defaults to config.seed.
    """
    if seed is None:
        seed = config.seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic (may slow down computation)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Get the appropriate computation device.

    Returns:
        CUDA device if available, otherwise CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_directories() -> None:
    """Create all necessary output directories if they don't exist."""
    directories = [
        config.paths.model_dir,
        config.paths.output_dir,
        config.paths.error_map_dir,
        config.paths.heatmap_dir,
        config.paths.report_dir,
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def print_config_summary() -> None:
    """Print a summary of the current configuration."""
    print("=" * 60)
    print("Configuration Summary")
    print("=" * 60)
    print(f"Backbone: {config.model.backbone_name}")
    print(f"Image Size: {config.data.image_size}x{config.data.image_size}")
    print(f"Patch Size: {config.data.patch_size}")
    print(f"Output Layers: {config.model.output_layers}")
    print(f"Device: {get_device()}")
    print(f"Coreset Ratio: {config.memory_bank.coreset_sampling_ratio}")
    print(f"Nearest Neighbors: {config.memory_bank.n_neighbors}")
    print(f"Dataset: {config.data.dataset_name}")
    print(f"Data Root: {config.data.data_root}")
    print("=" * 60)
