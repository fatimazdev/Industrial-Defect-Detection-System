"""
Pydantic schemas for the FastAPI defect detection API.

Defines request and response models for the REST API endpoints.
"""

from typing import Optional

from pydantic import BaseModel, Field


class DetectionRequest(BaseModel):
    """Request model for defect detection endpoint."""

    category: str = Field(
        ...,
        description="Product category (e.g., 'bottle', 'carpet', 'metal_nut')",
    )
    threshold: Optional[float] = Field(
        None,
        description="Anomaly score threshold for classification. "
                    "If not provided, uses the model's default threshold.",
        ge=0.0,
    )


class DetectionResponse(BaseModel):
    """Response model for defect detection results."""

    filename: str = Field(..., description="Original filename of the inspected image")
    category: str = Field(..., description="Product category")
    anomaly_score: float = Field(
        ...,
        description="Anomaly score (higher = more likely defective)",
        ge=0.0,
    )
    is_defective: bool = Field(
        ...,
        description="Whether the part is classified as defective",
    )
    threshold_used: Optional[float] = Field(
        None,
        description="Threshold used for classification",
    )
    error_map_path: Optional[str] = Field(
        None,
        description="Path to the generated error map image",
    )
    heatmap_path: Optional[str] = Field(
        None,
        description="Path to the heatmap overlay image",
    )
    visualization_path: Optional[str] = Field(
        None,
        description="Path to the composite visualization image",
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether a model is loaded")
    category: Optional[str] = Field(None, description="Currently loaded category")
    device: str = Field(..., description="Computation device being used")


class ErrorResponse(BaseModel):
    """Standard error response model."""

    detail: str = Field(..., description="Error description")
    error_code: str = Field(..., description="Error code for debugging")
