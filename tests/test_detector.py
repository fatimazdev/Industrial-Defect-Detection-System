"""
Unit tests for the anomaly detector and visualizer.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from src.inference.detector import AnomalyDetector
from src.inference.visualizer import (
    normalize_error_map,
    apply_colormap,
    overlay_heatmap,
    generate_visualization,
    save_error_map,
)
from src.models.patchcore import PatchCore
from src.models.memory_bank import MemoryBank


class TestAnomalyDetector:
    """Tests for the AnomalyDetector."""

    @pytest.fixture
    def mock_detector(self):
        """Create a detector with a pre-fitted memory bank."""
        # Create a simple memory bank with random features
        bank = MemoryBank(n_neighbors=3)
        features = np.random.randn(50, 384)
        bank.add_features(features)
        bank.build_index()

        model = PatchCore(memory_bank=bank, device=torch.device("cpu"))
        return AnomalyDetector(model=model, category="test")

    def test_detector_creation(self, mock_detector):
        """Test detector initialization."""
        assert mock_detector is not None
        assert mock_detector.category == "test"
        assert mock_detector.model is not None

    def test_preprocess_numpy(self, mock_detector):
        """Test preprocessing a numpy array image."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = mock_detector.preprocess(image)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 256)

    def test_preprocess_pil(self, mock_detector):
        """Test preprocessing a PIL image."""
        image = Image.fromarray(
            np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        )
        tensor = mock_detector.preprocess(image)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 256)

    def test_detect_returns_dict(self, mock_detector):
        """Test that detect returns a dictionary with expected keys."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = mock_detector.detect(image, return_error_map=True)

        assert isinstance(result, dict)
        assert "anomaly_score" in result
        assert "error_map" in result
        assert "category" in result
        assert result["category"] == "test"

    def test_detect_error_map_shape(self, mock_detector):
        """Test that error map has correct shape."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = mock_detector.detect(image, return_error_map=True)

        error_map = result["error_map"]
        assert error_map.shape == (256, 256)  # Same as input image

    def test_detect_score_range(self, mock_detector):
        """Test that anomaly score is non-negative."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = mock_detector.detect(image, return_error_map=True)

        assert result["anomaly_score"] >= 0

    def test_set_threshold(self, mock_detector):
        """Test setting threshold."""
        mock_detector.set_threshold(0.5)
        assert mock_detector.threshold == 0.5

    def test_detect_with_threshold(self, mock_detector):
        """Test detection with threshold set."""
        mock_detector.set_threshold(0.5)
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = mock_detector.detect(image, return_error_map=False)

        assert "is_defective" in result
        assert isinstance(result["is_defective"], bool)


class TestVisualizer:
    """Tests for visualization utilities."""

    def test_normalize_error_map_minmax(self):
        """Test min-max normalization."""
        error_map = np.array([[0.0, 0.5], [1.0, 2.0]])
        normalized = normalize_error_map(error_map, method="minmax")
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
        assert normalized[0, 0] == 0.0
        assert normalized[1, 1] == 1.0

    def test_normalize_error_map_quantile(self):
        """Test quantile normalization."""
        error_map = np.random.randn(100, 100)
        normalized = normalize_error_map(error_map, method="quantile")
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

    def test_apply_colormap(self):
        """Test colormap application."""
        error_map = np.random.rand(64, 64).astype(np.float32)
        heatmap = apply_colormap(error_map)
        assert heatmap.shape == (64, 64, 3)

    def test_overlay_heatmap(self):
        """Test heatmap overlay."""
        image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        heatmap = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        overlay = overlay_heatmap(image, heatmap, alpha=0.5)
        assert overlay.shape == (64, 64, 3)

    def test_generate_visualization(self, tmp_path):
        """Test visualization generation."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        error_map = np.random.rand(256, 256).astype(np.float32)

        save_path = str(tmp_path / "test_vis.png")
        vis = generate_visualization(
            image=image,
            error_map=error_map,
            anomaly_score=0.75,
            threshold=0.5,
            save_path=save_path,
        )

        assert vis is not None
        assert len(vis.shape) == 3  # RGB image

    def test_save_error_map(self, tmp_path):
        """Test saving error map to disk."""
        error_map = np.random.rand(64, 64).astype(np.float32)
        save_path = str(tmp_path / "test_error.png")
        save_error_map(error_map, save_path)

        import os
        assert os.path.exists(save_path)
