"""
Streamlit dashboard for the Industrial Defect Detection System.

Provides an interactive web interface for:
- Uploading product images for inspection
- Viewing real-time defect detection results
- Visualizing error maps and heatmaps
- Downloading inspection reports
"""

import os
import tempfile
from pathlib import Path
from typing import Optional

# Set non-interactive matplotlib backend for server use
import matplotlib
matplotlib.use("Agg")

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.config import config
from src.inference.detector import AnomalyDetector
from src.inference.visualizer import (
    generate_visualization,
    normalize_error_map,
)

# Page configuration
st.set_page_config(
    page_title=config.ui.page_title,
    page_icon=config.ui.page_icon,
    layout=config.ui.layout,
)


def load_detector(category: str) -> Optional[AnomalyDetector]:
    """
    Load a trained detector for the specified category.

    Args:
        category: Product category name.

    Returns:
        AnomalyDetector instance or None if not found.
    """
    try:
        detector = AnomalyDetector.from_pretrained(category=category)
        return detector
    except FileNotFoundError:
        return None


def get_available_categories() -> list:
    """Get list of categories with trained models."""
    model_dir = config.paths.model_dir
    if not os.path.exists(model_dir):
        return []
    return sorted([
        d for d in os.listdir(model_dir)
        if os.path.isdir(os.path.join(model_dir, d))
    ])


def create_anomaly_score_gauge(score: float, threshold: float) -> go.Figure:
    """
    Create a gauge chart for the anomaly score.

    Args:
        score: Anomaly score value.
        threshold: Classification threshold.

    Returns:
        Plotly figure object.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Anomaly Score"},
        delta={"reference": threshold},
        gauge={
            "axis": {"range": [None, max(score * 1.5, threshold * 2, 1.0)]},
            "bar": {"color": "darkred" if score > threshold else "darkgreen"},
            "steps": [
                {"range": [0, threshold], "color": "lightgreen"},
                {"range": [threshold, max(score * 1.5, threshold * 2, 1.0)],
                 "color": "lightcoral"},
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": threshold,
            },
        },
    ))
    fig.update_layout(height=300)
    return fig


def main():
    """Main Streamlit application."""
    st.title("🏭 Industrial Defect Detection System")
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Category selection
        categories = get_available_categories()
        if not categories:
            st.warning(
                "No trained models found. Please train a model first "
                "using `python -m src.training.train`"
            )
            st.stop()

        selected_category = st.selectbox(
            "Select Product Category",
            categories,
            index=0,
        )

        # Load detector
        detector = load_detector(selected_category)
        if detector is None:
            st.error(
                f"No trained model found for '{selected_category}'. "
                f"Please train it first."
            )
            st.stop()

        # Threshold configuration
        st.subheader("Detection Threshold")
        threshold = st.slider(
            "Anomaly Score Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="Higher values = more sensitive to defects",
        )
        detector.set_threshold(threshold)

        st.markdown("---")
        st.markdown("### 📊 Model Info")
        st.info(f"**Category:** {selected_category}")
        st.info(f"**Memory Bank Size:** {detector.model.memory_bank.size:,} features")
        st.info(f"**Feature Dimension:** {detector.model.memory_bank.feature_dim}")

    # Main content area
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("📸 Upload Image")

        upload_method = st.radio(
            "Choose upload method:",
            ["Upload from computer", "Use sample image"],
        )

        uploaded_image = None
        image_source = None

        if upload_method == "Upload from computer":
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=["png", "jpg", "jpeg", "bmp", "tiff"],
                help="Upload a product image for defect inspection",
            )
            if uploaded_file is not None:
                image_source = uploaded_file
        else:
            # Use a sample from the test dataset
            sample_dir = Path(config.data.data_root) / selected_category / "test"
            if sample_dir.exists():
                sample_images = []
                for defect_dir in sorted(sample_dir.iterdir()):
                    if defect_dir.is_dir():
                        images = list(defect_dir.glob("*.png"))[:2]
                        sample_images.extend(images)

                if sample_images:
                    selected_sample = st.selectbox(
                        "Select a sample image:",
                        [str(img.relative_to(sample_dir)) for img in sample_images],
                    )
                    image_source = sample_dir / selected_sample
                else:
                    st.warning("No sample images found in test dataset.")

        if image_source is not None:
            # Read image
            if isinstance(image_source, (str, Path)):
                image = cv2.imread(str(image_source))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                filename = Path(image_source).name
            else:
                file_bytes = np.frombuffer(image_source.read(), np.uint8)
                image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                filename = image_source.name

            # Display original image
            st.image(image, caption="Uploaded Image", use_container_width=True)

            # Run detection button
            if st.button("🔍 Run Defect Detection", type="primary", use_container_width=True):
                with st.spinner("Running defect detection..."):
                    # Run detection
                    result = detector.detect(image, return_error_map=True)

                    # Display results in the second column
                    with col2:
                        st.header("📊 Detection Results")

                        # Anomaly score gauge
                        gauge = create_anomaly_score_gauge(
                            result["anomaly_score"], threshold
                        )
                        st.plotly_chart(gauge, use_container_width=True)

                        # Classification result
                        is_defective = result["anomaly_score"] > threshold
                        if is_defective:
                            st.error(
                                f"❌ **DEFECT DETECTED**\n\n"
                                f"Anomaly Score: {result['anomaly_score']:.4f}\n"
                                f"Threshold: {threshold:.4f}"
                            )
                        else:
                            st.success(
                                f"✅ **PRODUCT IS NORMAL**\n\n"
                                f"Anomaly Score: {result['anomaly_score']:.4f}\n"
                                f"Threshold: {threshold:.4f}"
                            )

                        # Visualization
                        st.subheader("🔍 Defect Localization")
                        vis_image = generate_visualization(
                            image=image,
                            error_map=result["error_map"],
                            anomaly_score=result["anomaly_score"],
                            threshold=threshold,
                        )
                        st.image(vis_image, use_container_width=True)

                        # Download report
                        st.subheader("📥 Download Report")
                        report_data = {
                            "Filename": [filename],
                            "Category": [selected_category],
                            "Anomaly Score": [f"{result['anomaly_score']:.4f}"],
                            "Threshold": [f"{threshold:.4f}"],
                            "Classification": [
                                "Defective" if is_defective else "Normal"
                            ],
                        }
                        report_df = pd.DataFrame(report_data)
                        csv = report_df.to_csv(index=False)

                        st.download_button(
                            label="📄 Download CSV Report",
                            data=csv,
                            file_name=f"inspection_report_{filename}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

    # Footer
    st.markdown("---")
    st.markdown(
        "**Industrial Defect Detection System** | "
        "Powered by PatchCore Anomaly Detection | "
        "Built with PyTorch, FastAPI & Streamlit"
    )


if __name__ == "__main__":
    main()
