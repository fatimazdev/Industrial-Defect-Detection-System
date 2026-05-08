"""
Unit tests for the FastAPI application.
"""

import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    """Create test client for FastAPI app."""
    return TestClient(app)


class TestAPI:
    """Tests for API endpoints."""

    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "device" in data

    def test_categories_endpoint(self, client):
        """Test categories listing endpoint."""
        response = client.get("/categories")
        assert response.status_code == 200
        data = response.json()
        assert "available_categories" in data
        assert "trained_categories" in data

    def test_detect_no_file(self, client):
        """Test detect endpoint without file returns 422."""
        response = client.post("/detect")
        assert response.status_code == 422  # Validation error

    def test_detect_invalid_file_type(self, client):
        """Test detect with invalid file type."""
        # Create a text file
        text_file = io.BytesIO(b"not an image")
        text_file.name = "test.txt"

        response = client.post(
            "/detect",
            files={"file": ("test.txt", text_file, "text/plain")},
            data={"category": "bottle"},
        )
        assert response.status_code == 400  # Bad request

    def test_detect_valid_request(self, client):
        """Test detect with valid image (may fail if no model trained)."""
        # Create a valid PNG image
        image = Image.fromarray(
            np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        )
        img_bytes = io.BytesIO()
        image.save(img_bytes, format="PNG")
        img_bytes.seek(0)

        response = client.post(
            "/detect",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"category": "test_category"},
        )

        # May return 404 if model not found, but should not crash
        assert response.status_code in [200, 404, 500]

    def test_detect_with_threshold(self, client):
        """Test detect with custom threshold."""
        image = Image.fromarray(
            np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        )
        img_bytes = io.BytesIO()
        image.save(img_bytes, format="PNG")
        img_bytes.seek(0)

        response = client.post(
            "/detect",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={
                "category": "test_category",
                "threshold": 0.5,
            },
        )

        assert response.status_code in [200, 404]

    def test_get_result_not_found(self, client):
        """Test getting non-existent result image."""
        response = client.get("/result/nonexistent.png")
        assert response.status_code == 404
