"""
Anomaly detector for running inference with trained PatchCore models.

Provides a high-level interface for loading trained models and
running detection on new images.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import config
from src.data.transforms import get_test_transforms
from src.models.patchcore import PatchCore


class AnomalyDetector:
    """
    High-level anomaly detector for industrial defect detection.

    Wraps the PatchCore model with convenient methods for loading
    trained models, processing images, and returning results.

    Attributes:
        model: The underlying PatchCore model.
        category: The category this detector is trained for.
        transform: Image transformation pipeline.
        threshold: Anomaly score threshold for classification.
    """

    def __init__(
        self,
        model: Optional[PatchCore] = None,
        category: Optional[str] = None,
        threshold: Optional[float] = None,
    ):
        """
        Initialize the detector.

        Args:
            model: Trained PatchCore model. Loaded from disk if None.
            category: Category name. Required if loading from disk.
            threshold: Anomaly score threshold. Auto-determined if None.
        """
        self.model = model
        self.category = category
        self.threshold = threshold
        self.transform = get_test_transforms()

    @classmethod
    def from_pretrained(
        cls,
        category: str,
        model_dir: Optional[str] = None,
        threshold: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> "AnomalyDetector":
        """
        Load a pre-trained detector from disk.

        Args:
            category: Category name (e.g., 'bottle', 'carpet').
            model_dir: Directory containing trained models.
            threshold: Anomaly score threshold.
            device: Computation device.

        Returns:
            Loaded AnomalyDetector instance.
        """
        if model_dir is None:
            model_dir = os.path.join(config.paths.model_dir, category)

        if not os.path.exists(model_dir):
            raise FileNotFoundError(
                f"No trained model found at {model_dir}. "
                f"Please train the model first using train.py"
            )

        model = PatchCore.load(model_dir, device=device)
        return cls(model=model, category=category, threshold=threshold)

    def preprocess(self, image: Union[str, Path, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess an input image for inference.

        Args:
            image: Input image as file path, numpy array, or PIL Image.

        Returns:
            Preprocessed image tensor of shape (C, H, W).
        """
        if isinstance(image, (str, Path)):
            # Load from file path
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            # Convert numpy array (OpenCV format BGR) to PIL RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)

        # Apply transforms
        tensor = self.transform(image)
        return tensor

    def detect(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        return_error_map: bool = True,
    ) -> Dict:
        """
        Run defect detection on a single image.

        Args:
            image: Input image (path, numpy array, or PIL Image).
            return_error_map: Whether to include the error map in results.

        Returns:
            Dictionary with:
                - 'anomaly_score': Float defect severity score.
                - 'is_defective': Boolean classification result.
                - 'error_map': 2D numpy array (if return_error_map=True).
                - 'category': Category name (if available).
        """
        # Preprocess
        tensor = self.preprocess(image)

        # Run inference
        anomaly_score, error_map = self.model.predict(tensor)

        # Determine classification
        if self.threshold is not None:
            is_defective = anomaly_score > self.threshold
        else:
            # Without threshold, return raw score
            is_defective = None

        result = {
            "anomaly_score": float(anomaly_score),
            "is_defective": is_defective,
            "category": self.category,
        }

        if return_error_map:
            result["error_map"] = error_map

        return result

    def detect_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        return_error_maps: bool = False,
    ) -> List[Dict]:
        """
        Run defect detection on multiple images.

        Args:
            images: List of input images.
            return_error_maps: Whether to include error maps.

        Returns:
            List of result dictionaries.
        """
        results = []
        for image in images:
            result = self.detect(image, return_error_map=return_error_maps)
            results.append(result)
        return results

    def set_threshold(self, threshold: float) -> None:
        """
        Set the anomaly score threshold for classification.

        Args:
            threshold: Anomaly score threshold value.
        """
        self.threshold = threshold
