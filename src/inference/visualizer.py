"""
Visualization utilities for defect detection results.

Generates error maps, heatmap overlays, and composite visualizations
to help operators understand where defects are located in the inspected parts.
"""

import os
from typing import Optional, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import config


def normalize_error_map(
    error_map: np.ndarray,
    method: str = "minmax",
) -> np.ndarray:
    """
    Normalize an error map to [0, 1] range for visualization.

    Args:
        error_map: Raw error map as 2D numpy array.
        method: Normalization method ('minmax' or 'quantile').

    Returns:
        Normalized error map in [0, 1] range.
    """
    if method == "minmax":
        # Min-max normalization
        min_val = error_map.min()
        max_val = error_map.max()
        if max_val - min_val > 0:
            normalized = (error_map - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(error_map)
    elif method == "quantile":
        # Clip outliers at 95th percentile for better visualization
        p95 = np.percentile(error_map, 95)
        normalized = np.clip(error_map / p95, 0, 1)
    else:
        normalized = error_map

    return normalized


def apply_colormap(
    error_map: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Apply a colormap to the error map for visualization.

    Args:
        error_map: Normalized error map in [0, 1] range.
        colormap: OpenCV colormap constant (default: JET).

    Returns:
        Colored heatmap as BGR numpy array.
    """
    # Convert to uint8 for OpenCV
    error_uint8 = (error_map * 255).astype(np.uint8)
    # Apply colormap
    heatmap = cv2.applyColorMap(error_uint8, colormap)
    return heatmap


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Overlay a heatmap on the original image.

    Args:
        image: Original image as BGR numpy array (H, W, 3).
        heatmap: Colored heatmap as BGR numpy array (H, W, 3).
        alpha: Transparency of the heatmap overlay (0 = transparent, 1 = opaque).

    Returns:
        Blended image with heatmap overlay.
    """
    return cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)


def generate_visualization(
    image: np.ndarray,
    error_map: np.ndarray,
    anomaly_score: float,
    threshold: Optional[float] = None,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """
    Generate a comprehensive visualization of defect detection results.

    Creates a 2x2 grid showing:
    1. Original image
    2. Error map (heatmap)
    3. Heatmap overlay on original
    4. Binary defect mask (if threshold provided)

    Args:
        image: Original image as RGB numpy array.
        error_map: 2D error map array.
        anomaly_score: Overall anomaly score.
        threshold: Anomaly score threshold (optional).
        save_path: Path to save the visualization (optional).

    Returns:
        Composite visualization as RGB numpy array.
    """
    # Ensure image is in RGB format
    if image.shape[-1] == 3:
        display_image = image.copy()
    else:
        display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Normalize error map
    normalized_error = normalize_error_map(error_map)

    # Resize error map to match image dimensions if needed
    if normalized_error.shape[:2] != display_image.shape[:2]:
        normalized_error = cv2.resize(
            normalized_error,
            (display_image.shape[1], display_image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    # Create heatmap
    heatmap = apply_colormap(normalized_error)

    # Create overlay
    overlay = overlay_heatmap(display_image, heatmap)

    # Create binary mask if threshold is provided
    if threshold is not None:
        binary_mask = (normalized_error > threshold).astype(np.uint8) * 255
    else:
        binary_mask = np.zeros_like(normalized_error, dtype=np.uint8)

    # Create 2x2 grid visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Original image
    axes[0, 0].imshow(display_image)
    axes[0, 0].set_title("Original Image", fontsize=12)
    axes[0, 0].axis("off")

    # Error map
    im1 = axes[0, 1].imshow(normalized_error, cmap="jet", vmin=0, vmax=1)
    axes[0, 1].set_title(f"Error Map (Score: {anomaly_score:.4f})", fontsize=12)
    axes[0, 1].axis("off")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Heatmap overlay
    axes[1, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Heatmap Overlay", fontsize=12)
    axes[1, 0].axis("off")

    # Binary mask
    axes[1, 1].imshow(binary_mask, cmap="Reds", vmin=0, vmax=255)
    axes[1, 1].set_title(
        f"Defect Mask (Threshold: {threshold:.4f})" if threshold is not None
        else "Defect Mask (No Threshold)",
        fontsize=12,
    )
    axes[1, 1].axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to {save_path}")

    # Convert plot to numpy array
    fig.canvas.draw()
    # Compatibility: tostring_rgb renamed to tostring_argb in newer matplotlib
    try:
        vis_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        vis_image = vis_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    except AttributeError:
        # tostring_argb returns RGBA (4 channels), drop alpha channel
        vis_image = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        vis_image = vis_image.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        vis_image = vis_image[:, :, :3]  # Drop alpha channel
    plt.close(fig)

    return vis_image


def save_error_map(
    error_map: np.ndarray,
    save_path: str,
    colormap: int = cv2.COLORMAP_JET,
) -> None:
    """
    Save a standalone error map heatmap to disk.

    Args:
        error_map: 2D error map array.
        save_path: Path to save the image.
        colormap: OpenCV colormap constant.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    normalized = normalize_error_map(error_map)
    heatmap = apply_colormap(normalized, colormap)
    cv2.imwrite(save_path, heatmap)
