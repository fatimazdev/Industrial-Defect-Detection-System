"""
PatchCore algorithm implementation for industrial defect detection.

PatchCore is an unsupervised anomaly detection method that:
1. Extracts patch-level features from normal training images using a
   pre-trained CNN backbone (ResNet-18).
2. Stores these features in a memory bank with KD-Tree indexing.
3. During inference, computes anomaly scores based on the distance
   between test patch features and their nearest neighbors in the
   memory bank.

Reference:
"Towards Total Recall in Industrial Anomaly Detection" (PatchCore)
- https://arxiv.org/abs/2106.08265
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.config import config
from src.data.transforms import extract_patches, reconstruct_from_patches
from src.models.backbone import ResNetFeatureExtractor, SimpleCNN, create_backbone
from src.models.memory_bank import MemoryBank


class PatchCore:
    """
    PatchCore anomaly detection model.

    This is the main orchestrator class that combines the backbone feature
    extractor and memory bank into a complete anomaly detection pipeline.

    Attributes:
        backbone: ResNet-18 feature extractor.
        memory_bank: Memory bank storing normal feature embeddings.
        device: Device (CPU/GPU) for computation.
        image_size: Input image size.
        patch_size: Size of patches for feature extraction.
    """

    def __init__(
        self,
        backbone: Optional[Union[ResNetFeatureExtractor, SimpleCNN, nn.Module]] = None,
        memory_bank: Optional[MemoryBank] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the PatchCore model.

        Args:
            backbone: Feature extractor backbone (ResNetFeatureExtractor or
                     SimpleCNN). Created from config if None.
            memory_bank: Memory bank for storing normal features.
                        Created fresh if None.
            device: Computation device. Auto-detected if None.
        """
        if device is None:
            self.device = torch.device(
                config.model.device if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device

        self.backbone = backbone or create_backbone(self.device)
        self.memory_bank = memory_bank or MemoryBank()

        self.image_size = config.data.image_size
        self.patch_size = config.data.patch_size

    @torch.no_grad()
    def extract_features(
        self,
        images: torch.Tensor,
    ) -> np.ndarray:
        """
        Extract patch-level features from a batch of images.

        The process:
        1. Pass images through ResNet-18 backbone
        2. Extract features from intermediate layers (layer2, layer3)
        3. Concatenate multi-scale features
        4. Reshape to patch-level feature vectors

        Args:
            images: Batch of images of shape (B, C, H, W).

        Returns:
            NumPy array of patch features with shape (B * num_patches, D)
            where D is the total feature dimension.
        """
        images = images.to(self.device)

        # Extract multi-scale features from backbone
        layer_features = self.backbone(images)

        # Find the largest spatial size among all layers
        # This handles backbones where layers have different resolutions
        # (e.g., SimpleCNN: layer2=H/4,W/4, layer3=H/8,W/8)
        max_h = max(f.shape[2] for f in layer_features.values())
        max_w = max(f.shape[3] for f in layer_features.values())

        all_patch_features = []

        for layer_name, features in layer_features.items():
            # features shape: (B, C, H_out, W_out)
            batch_size, channels, height, width = features.shape

            # Upsample smaller feature maps to match the largest spatial size
            if height != max_h or width != max_w:
                features = torch.nn.functional.interpolate(
                    features,
                    size=(max_h, max_w),
                    mode="bilinear",
                    align_corners=False,
                )

            # Reshape to patch-level: each spatial position is a patch feature
            # Shape: (B * H_out * W_out, C)
            patch_features = features.permute(0, 2, 3, 1).contiguous()
            patch_features = patch_features.view(-1, channels)

            # Normalize features to unit length (L2 normalization)
            patch_features = torch.nn.functional.normalize(
                patch_features, p=2, dim=1
            )

            all_patch_features.append(patch_features)

        # Concatenate features from all layers
        # Shape: (B * num_patches, total_feature_dim)
        combined_features = torch.cat(all_patch_features, dim=1)

        return combined_features.cpu().numpy()

    @torch.no_grad()
    def fit(self, train_loader: torch.utils.data.DataLoader) -> None:
        """
        Train the model by extracting features from normal images.

        This is the "training" phase of PatchCore. It:
        1. Extracts patch features from all normal training images
        2. Stores them in the memory bank
        3. Applies coreset subsampling for efficiency
        4. Builds KD-Tree index for fast search

        Args:
            train_loader: DataLoader providing normal training images.
        """
        print("Extracting features from normal training images...")
        all_features = []

        for batch in tqdm(train_loader, desc="Feature Extraction"):
            images = batch["image"]
            features = self.extract_features(images)
            all_features.append(features)

        # Concatenate all extracted features
        features = np.vstack(all_features)
        print(f"Extracted {features.shape[0]} patch features "
              f"with dimension {features.shape[1]}")

        # Add to memory bank
        self.memory_bank.add_features(features)

        # Apply coreset subsampling
        print(f"Applying coreset subsampling "
              f"(ratio={config.memory_bank.coreset_sampling_ratio})...")
        self.memory_bank.coreset_subsample()
        print(f"Memory bank size after subsampling: {self.memory_bank.size}")

        # Build KD-Tree index
        print("Building KD-Tree index for fast search...")
        self.memory_bank.build_index()
        print("Training complete.")

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
    ) -> Tuple[float, np.ndarray]:
        """
        Predict anomaly score and generate error map for a single image.

        Args:
            image: Single image tensor of shape (C, H, W).

        Returns:
            Tuple of (anomaly_score, error_map):
                - anomaly_score: Float indicating overall defect severity.
                  Higher values = more likely defective.
                - error_map: 2D numpy array of shape (H, W) with per-pixel
                  anomaly scores. Used for visualization.
        """
        if not self.memory_bank.is_fitted:
            raise RuntimeError(
                "Memory bank not fitted. Call fit() or load a pre-trained model."
            )

        # Add batch dimension
        image_batch = image.unsqueeze(0)

        # Extract patch features
        patch_features = self.extract_features(image_batch)
        # patch_features shape: (num_patches, feature_dim)

        # Search nearest neighbors in memory bank
        distances, _ = self.memory_bank.search(patch_features)

        # Anomaly score for each patch = distance to nearest neighbor
        patch_scores = distances[:, 0]  # Use distance to closest neighbor

        # Overall image-level anomaly score = max patch score
        anomaly_score = float(patch_scores.max())

        # Reconstruct 2D error map from patch scores
        grid_size = self.image_size // self.patch_size
        error_map = patch_scores.reshape(grid_size, grid_size)

        # Upsample error map to original image size
        error_map = torch.from_numpy(error_map).float()
        error_map = torch.nn.functional.interpolate(
            error_map.unsqueeze(0).unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        error_map = error_map.squeeze().cpu().numpy()

        return anomaly_score, error_map

    def save(self, path: str) -> None:
        """
        Save the model (memory bank) to disk.

        Args:
            path: Directory path to save to.
        """
        import os
        os.makedirs(path, exist_ok=True)

        # Save memory bank
        bank_path = os.path.join(path, "memory_bank.pkl")
        self.memory_bank.save(bank_path)
        print(f"Model saved to {bank_path}")

    @classmethod
    def load(cls, path: str, device: Optional[torch.device] = None) -> "PatchCore":
        """
        Load a pre-trained model from disk.

        Args:
            path: Directory path to load from.
            device: Device to place the model on.

        Returns:
            Loaded PatchCore instance.
        """
        import os

        bank_path = os.path.join(path, "memory_bank.pkl")
        memory_bank = MemoryBank.load(bank_path)

        # Rebuild index
        memory_bank.build_index()

        return cls(memory_bank=memory_bank, device=device)
