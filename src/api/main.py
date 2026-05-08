"""
FastAPI application for industrial defect detection.

Provides REST API endpoints for:
- Health check
- Image upload and defect detection
- Result retrieval
"""

import os
import uuid
from pathlib import Path
from typing import Dict, Optional

# Set non-interactive matplotlib backend for server use
import matplotlib
matplotlib.use("Agg")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.api.schemas import (
    DetectionResponse,
    ErrorResponse,
    HealthResponse,
)
from src.config import config
from src.inference.detector import AnomalyDetector
from src.inference.visualizer import (
    generate_visualization,
    save_error_map,
)

# Initialize FastAPI app
app = FastAPI(
    title="Industrial Defect Detection API",
    description="REST API for PatchCore-based industrial anomaly detection",
    version="1.0.0",
)

# Global detector instance (lazy-loaded)
_detector: Optional[AnomalyDetector] = None
_current_category: Optional[str] = None


def get_detector(category: str) -> AnomalyDetector:
    """
    Get or initialize the anomaly detector for a specific category.

    Args:
        category: Product category name.

    Returns:
        AnomalyDetector instance.
    """
    global _detector, _current_category

    if _detector is None or _current_category != category:
        _detector = AnomalyDetector.from_pretrained(category=category)
        _current_category = category

    return _detector


def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed extension."""
    allowed_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    ext = Path(filename).suffix.lower()
    return ext in allowed_extensions


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=_detector is not None,
        category=_current_category,
        device=config.model.device,
    )


@app.post("/detect", response_model=DetectionResponse)
async def detect_defect(
    file: UploadFile = File(...),
    category: str = Form(...),
    threshold: Optional[float] = Form(None),
):
    """
    Upload an image and run defect detection.

    Args:
        file: Image file to inspect.
        category: Product category (e.g., 'bottle', 'carpet').
        threshold: Optional anomaly score threshold.

    Returns:
        Detection results including anomaly score and classification.
    """
    # Validate file
    if not allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"File type not supported: {file.filename}. "
                   f"Supported: PNG, JPG, BMP, TIFF",
        )

    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Please upload a valid image file.",
        )

    # Get detector
    try:
        detector = get_detector(category)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e),
        )

    # Set threshold if provided
    if threshold is not None:
        detector.set_threshold(threshold)

    # Run detection
    result = detector.detect(image, return_error_map=True)

    # Generate unique filename for outputs
    output_id = str(uuid.uuid4())[:8]
    base_filename = Path(file.filename).stem

    # Save error map
    error_map_path = os.path.join(
        config.paths.error_map_dir,
        f"{base_filename}_{output_id}_error_map.png",
    )
    save_error_map(result["error_map"], error_map_path)

    # Generate and save visualization
    vis_path = os.path.join(
        config.paths.heatmap_dir,
        f"{base_filename}_{output_id}_visualization.png",
    )
    generate_visualization(
        image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        error_map=result["error_map"],
        anomaly_score=result["anomaly_score"],
        threshold=detector.threshold,
        save_path=vis_path,
    )

    # Determine classification
    is_defective = False
    if detector.threshold is not None:
        is_defective = result["anomaly_score"] > detector.threshold

    return DetectionResponse(
        filename=file.filename,
        category=category,
        anomaly_score=result["anomaly_score"],
        is_defective=is_defective,
        threshold_used=detector.threshold,
        error_map_path=error_map_path,
        heatmap_path=None,
        visualization_path=vis_path,
    )


@app.get("/result/{image_path:path}")
async def get_result_image(image_path: str):
    """
    Retrieve a generated result image by path.

    Args:
        image_path: Relative path to the result image.

    Returns:
        The image file.
    """
    full_path = os.path.join(config.paths.output_dir, image_path)
    if not os.path.exists(full_path):
        raise HTTPException(
            status_code=404,
            detail=f"Result image not found: {image_path}",
        )
    return FileResponse(full_path)


@app.get("/categories")
async def list_categories():
    """List all available trained categories."""
    from src.data.dataset import get_categories

    categories = get_categories(config.data.data_root)
    trained = []

    model_dir = config.paths.model_dir
    if os.path.exists(model_dir):
        trained = [
            d for d in os.listdir(model_dir)
            if os.path.isdir(os.path.join(model_dir, d))
        ]

    return {
        "available_categories": categories,
        "trained_categories": trained,
    }


def run_api():
    """Run the API server."""
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=config.api.host,
        port=config.api.port,
        log_level=config.api.log_level,
        reload=False,
    )


if __name__ == "__main__":
    run_api()
