"""
Training script for the PatchCore defect detection model.

Since PatchCore is an unsupervised method, "training" consists of:
1. Loading normal (defect-free) training images
2. Extracting patch-level features using the pre-trained backbone
3. Building the memory bank with coreset subsampling
4. Saving the trained model for inference
"""

import argparse
import os
from typing import Optional

import torch

from src.config import config
from src.data.dataset import MVTecADDataset, get_categories
from src.data.transforms import get_train_transforms
from src.models.patchcore import PatchCore
from src.training.utils import (
    ensure_directories,
    get_device,
    print_config_summary,
    set_seed,
)
from torch.utils.data import DataLoader


def train_category(
    category: str,
    model_dir: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> PatchCore:
    """
    Train (fit) a PatchCore model for a specific category.

    Args:
        category: Object/texture category name (e.g., 'bottle', 'carpet').
        model_dir: Directory to save the trained model.
        device: Computation device.

    Returns:
        Trained PatchCore model.
    """
    if model_dir is None:
        model_dir = os.path.join(config.paths.model_dir, category)

    if device is None:
        device = get_device()

    print(f"\n{'='*60}")
    print(f"Training PatchCore for category: {category}")
    print(f"{'='*60}")

    # Create dataset for normal training images
    train_dataset = MVTecADDataset(
        root_dir=config.data.data_root,
        category=category,
        split="train",
        transform=get_train_transforms(),
        is_normal=True,
    )

    print(f"Found {len(train_dataset)} normal training images")

    if len(train_dataset) == 0:
        raise ValueError(
            f"No training images found for category '{category}'. "
            f"Please check the dataset path: {config.data.data_root}"
        )

    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
    )

    # Initialize PatchCore model
    model = PatchCore(device=device)

    # Fit the model (extract features, build memory bank)
    model.fit(train_loader)

    # Save the model
    model.save(model_dir)
    print(f"Model saved to {model_dir}")

    return model


def train_all_categories(
    categories: Optional[list] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Train PatchCore models for multiple categories.

    Args:
        categories: List of category names. If None, trains all available.
        device: Computation device.

    Returns:
        Dictionary mapping category names to trained PatchCore models.
    """
    if categories is None:
        categories = get_categories(config.data.data_root)

    if not categories:
        print(f"No categories found in {config.data.data_root}")
        print("Please download the MVTec AD dataset first.")
        return {}

    print(f"\nTraining models for {len(categories)} categories:")
    for cat in categories:
        print(f"  - {cat}")

    models = {}
    for category in categories:
        model = train_category(category, device=device)
        models[category] = model

    return models


def main():
    """Main entry point for training."""
    parser = argparse.ArgumentParser(
        description="Train PatchCore defect detection model"
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Category to train (default: train all categories)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--backbone-mode",
        type=str,
        default=None,
        choices=["auto", "pretrained", "simple"],
        help="Backbone mode: auto (try pretrained, fallback to simple), "
             "pretrained (ResNet-18 only), simple (no weights needed)",
    )

    args = parser.parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    # Override backbone mode if specified
    if args.backbone_mode:
        config.model.backbone_mode = args.backbone_mode
        print(f"[Config] Backbone mode set to: {args.backbone_mode}")

    # Ensure output directories exist
    ensure_directories()

    # Print configuration
    print_config_summary()

    # Determine device
    device = None
    if args.device:
        device = torch.device(args.device)

    # Train
    if args.category:
        train_category(args.category, device=device)
    else:
        train_all_categories(device=device)


if __name__ == "__main__":
    main()
