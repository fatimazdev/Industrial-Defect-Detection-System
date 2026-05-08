"""
Unit tests for the PatchCore algorithm implementation.
"""

import numpy as np
import pytest
import torch

from src.models.backbone import ResNetFeatureExtractor, create_backbone
from src.models.memory_bank import MemoryBank
from src.models.patchcore import PatchCore
from src.data.transforms import extract_patches, reconstruct_from_patches


class TestBackbone:
    """Tests for the ResNet-18 feature extractor."""

    def test_backbone_creation(self):
        """Test that backbone can be created."""
        backbone = create_backbone(device=torch.device("cpu"))
        assert backbone is not None
        assert isinstance(backbone, ResNetFeatureExtractor)

    def test_backbone_feature_extraction(self):
        """Test that backbone extracts features correctly."""
        backbone = create_backbone(device=torch.device("cpu"))
        batch = torch.randn(2, 3, 256, 256)
        features = backbone(batch)

        # Should have features from layer2 and layer3
        assert "layer2" in features
        assert "layer3" in features

        # Check shapes
        assert features["layer2"].shape[1] == 128  # ResNet-18 layer2 channels
        assert features["layer3"].shape[1] == 256  # ResNet-18 layer3 channels

    def test_backbone_eval_mode(self):
        """Test that backbone is in eval mode by default."""
        backbone = create_backbone(device=torch.device("cpu"))
        assert not backbone.training

    def test_backbone_frozen_params(self):
        """Test that backbone parameters are frozen."""
        backbone = create_backbone(device=torch.device("cpu"))
        for param in backbone.parameters():
            assert not param.requires_grad


class TestMemoryBank:
    """Tests for the Memory Bank."""

    def test_empty_bank(self):
        """Test that empty bank has size 0."""
        bank = MemoryBank()
        assert bank.size == 0
        assert bank.feature_dim == 0

    def test_add_features(self):
        """Test adding features to the bank."""
        bank = MemoryBank()
        features = np.random.randn(100, 384)
        bank.add_features(features)
        assert bank.size == 100
        assert bank.feature_dim == 384

    def test_build_index(self):
        """Test building KD-Tree index."""
        bank = MemoryBank()
        features = np.random.randn(100, 384)
        bank.add_features(features)
        bank.build_index()
        assert bank.is_fitted

    def test_search(self):
        """Test nearest neighbor search."""
        bank = MemoryBank(n_neighbors=3)
        features = np.random.randn(100, 384)
        bank.add_features(features)
        bank.build_index()

        query = np.random.randn(5, 384)
        distances, indices = bank.search(query)

        assert distances.shape == (5, 3)
        assert indices.shape == (5, 3)
        assert np.all(distances >= 0)

    def test_coreset_subsample(self):
        """Test coreset subsampling."""
        bank = MemoryBank()
        features = np.random.randn(1000, 384)
        bank.add_features(features)
        assert bank.size == 1000

        bank.coreset_subsample(ratio=0.1)
        assert bank.size <= 100  # 10% of 1000

    def test_save_load(self, tmp_path):
        """Test saving and loading memory bank."""
        bank = MemoryBank()
        features = np.random.randn(50, 384)
        bank.add_features(features)
        bank.build_index()

        save_path = tmp_path / "test_bank.pkl"
        bank.save(str(save_path))

        loaded_bank = MemoryBank.load(str(save_path))
        assert loaded_bank.size == 50
        assert loaded_bank.feature_dim == 384
        assert loaded_bank.is_fitted


class TestPatchCore:
    """Tests for the PatchCore algorithm."""

    def test_model_creation(self):
        """Test that PatchCore model can be created."""
        model = PatchCore(device=torch.device("cpu"))
        assert model is not None
        assert model.backbone is not None
        assert model.memory_bank is not None

    def test_feature_extraction(self):
        """Test feature extraction from images."""
        model = PatchCore(device=torch.device("cpu"))
        images = torch.randn(2, 3, 256, 256)
        features = model.extract_features(images)

        # Should be numpy array
        assert isinstance(features, np.ndarray)
        assert features.shape[0] > 0  # Has patches
        assert features.shape[1] > 0  # Has feature dimension

    def test_predict_without_fit_raises_error(self):
        """Test that predict raises error without fitting."""
        model = PatchCore(device=torch.device("cpu"))
        image = torch.randn(3, 256, 256)

        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(image)


class TestTransforms:
    """Tests for data transforms."""

    def test_extract_patches(self):
        """Test patch extraction."""
        image = torch.randn(3, 256, 256)
        patches = extract_patches(image, patch_size=16, stride=16)

        # Calculate expected number of patches
        expected_patches = (256 // 16) * (256 // 16)  # 16x16 grid = 256 patches
        assert patches.shape[0] == expected_patches
        assert patches.shape[1] == 3  # RGB channels
        assert patches.shape[2] == 16  # Patch height
        assert patches.shape[3] == 16  # Patch width

    def test_reconstruct_from_patches(self):
        """Test reconstruction of spatial map from patches."""
        num_patches = 16 * 16  # 256 patches for 256x256 image with 16x16 patches
        feature_dim = 384
        patches = torch.randn(num_patches, feature_dim)

        spatial_map = reconstruct_from_patches(
            patches, image_size=256, patch_size=16, stride=16
        )

        assert spatial_map.shape[0] == 16  # Grid height
        assert spatial_map.shape[1] == 16  # Grid width
        assert spatial_map.shape[2] == feature_dim
