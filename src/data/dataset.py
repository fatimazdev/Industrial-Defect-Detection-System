"""
Dataset loader for MVTec AD (Anomaly Detection) dataset.

Handles downloading, loading, and preprocessing of the MVTec AD dataset.
Provides separate loaders for normal (training) and test (normal + defective) samples.
"""

import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.config import config
from src.data.transforms import get_train_transforms, get_test_transforms


# MVTec AD dataset URL
MVTEC_AD_URL = "https://www.mydrive.ch/sites/77e37344cf47372711c068b16fa6269c/downloads/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"


class MVTecADDataset(Dataset):
    """
    MVTec AD dataset for anomaly detection.

    The dataset contains images of textures and objects with both
    normal (defect-free) and anomalous (defective) samples.

    Attributes:
        root_dir: Root directory of the dataset.
        category: Object/texture category (e.g., 'bottle', 'carpet').
        split: 'train' for normal samples, 'test' for evaluation.
        transform: Image transformation pipeline.
        is_normal: If True, only load normal samples.
    """

    def __init__(
        self,
        root_dir: str,
        category: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        is_normal: bool = True,
    ):
        """
        Initialize the dataset.

        Args:
            root_dir: Root directory containing MVTec AD data.
            category: Object/texture category name.
            split: 'train' or 'test'.
            transform: Optional transform to apply to images.
            is_normal: If True, load only 'good' (normal) samples.
                       If False, load all samples including defective.
        """
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.is_normal = is_normal

        self.image_paths: List[Path] = []
        self.labels: List[int] = []  # 0 = normal, 1 = defective
        self.defect_types: List[str] = []

        self._load_samples()

    def _load_samples(self) -> None:
        """Load image paths and labels for the specified split and category."""
        split_dir = self.root_dir / self.category / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Directory not found: {split_dir}. "
                f"Please ensure the MVTec AD dataset is downloaded."
            )

        if self.split == "train":
            # Training split only contains 'good' (normal) samples
            good_dir = split_dir / "good"
            if good_dir.exists():
                for img_path in sorted(good_dir.iterdir()):
                    if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                        self.image_paths.append(img_path)
                        self.labels.append(0)  # Normal
                        self.defect_types.append("good")
        else:
            # Test split contains 'good' + various defect types
            for defect_dir in sorted(split_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue

                defect_type = defect_dir.name
                is_normal_sample = defect_type == "good"

                # Skip defective samples if is_normal=True
                if self.is_normal and not is_normal_sample:
                    continue

                for img_path in sorted(defect_dir.iterdir()):
                    if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                        self.image_paths.append(img_path)
                        self.labels.append(0 if is_normal_sample else 1)
                        self.defect_types.append(defect_type)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample from the dataset.

        Returns:
            Dictionary with:
                - 'image': Transformed image tensor
                - 'label': 0 for normal, 1 for defective
                - 'image_path': Original file path
                - 'defect_type': Type of defect (or 'good' for normal)
        """
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": self.labels[idx],
            "image_path": str(img_path),
            "defect_type": self.defect_types[idx],
        }


def get_categories(data_root: str) -> List[str]:
    """
    Get list of available categories in the MVTec AD dataset.

    Args:
        data_root: Root directory of the dataset.

    Returns:
        List of category names (e.g., ['bottle', 'cable', 'capsule', ...]).
    """
    data_root = Path(data_root)
    if not data_root.exists():
        return []

    return sorted([
        d.name for d in data_root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])


def create_dataloaders(
    category: str,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, test-normal, and test-defective dataloaders for a category.

    Args:
        category: Object/texture category name.
        batch_size: Batch size. Defaults to config value.
        num_workers: Number of worker processes. Defaults to config value.

    Returns:
        Tuple of (train_loader, test_normal_loader, test_defective_loader).
    """
    if batch_size is None:
        batch_size = config.training.batch_size
    if num_workers is None:
        num_workers = config.training.num_workers

    data_root = config.data.data_root
    train_transform = get_train_transforms()
    test_transform = get_test_transforms()

    # Training dataset: only normal samples
    train_dataset = MVTecADDataset(
        root_dir=data_root,
        category=category,
        split="train",
        transform=train_transform,
        is_normal=True,
    )

    # Test normal dataset
    test_normal_dataset = MVTecADDataset(
        root_dir=data_root,
        category=category,
        split="test",
        transform=test_transform,
        is_normal=True,
    )

    # Test defective dataset (all samples including defective)
    test_defective_dataset = MVTecADDataset(
        root_dir=data_root,
        category=category,
        split="test",
        transform=test_transform,
        is_normal=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.training.pin_memory,
    )

    test_normal_loader = DataLoader(
        test_normal_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.training.pin_memory,
    )

    test_defective_loader = DataLoader(
        test_defective_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.training.pin_memory,
    )

    return train_loader, test_normal_loader, test_defective_loader


def download_mvtec_ad(data_root: str) -> None:
    """
    Download and extract the MVTec AD dataset.

    Args:
        data_root: Directory where the dataset will be stored.
    """
    data_root = Path(data_root)
    if data_root.exists() and any(data_root.iterdir()):
        print(f"MVTec AD dataset already exists at {data_root}")
        return

    print("Downloading MVTec AD dataset...")
    os.makedirs(data_root.parent, exist_ok=True)

    archive_path = data_root.parent / "mvtec_anomaly_detection.tar.xz"

    # Download with progress bar
    def progress_hook(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 // total_size)
            print(f"\rDownloading: {percent}%", end="")

    urllib.request.urlretrieve(MVTEC_AD_URL, archive_path, reporthook=progress_hook)
    print("\nDownload complete. Extracting...")

    # Extract tar.xz archive
    with tarfile.open(archive_path, "r:xz") as tar:
        tar.extractall(path=data_root.parent)

    # Remove archive
    archive_path.unlink()
    print(f"Dataset extracted to {data_root}")
