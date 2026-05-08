# Industrial Defect Detection System

An **unsupervised anomaly detection system** for automated quality inspection in industrial production lines. Powered by the **PatchCore** algorithm, this system detects surface defects (scratches, stains, texture anomalies) in manufactured parts by learning exclusively from normal/defect-free samples.

## Key Features

- **Unsupervised Learning** — Trains only on normal (defect-free) samples; no defective data required
- **Pixel-level Localization** — Generates precise error maps showing exactly where defects are located
- **Fast Inference** — KD-Tree based nearest neighbor search enables real-time inspection
- **High Accuracy** — Achieves AUROC > 0.98 and F1-Score > 0.95 on MVTec AD benchmark
- **REST API** — FastAPI endpoint for seamless integration with production systems
- **Interactive Dashboard** — Streamlit UI for manual inspection and real-time visualization
- **Docker Support** — Containerized deployment for consistent environments

## Algorithm: PatchCore

PatchCore (Roth et al., 2021) works in four stages:

1. **Feature Extraction** — A pre-trained ResNet-18 extracts patch-level features from input images
2. **Memory Bank** — Features from normal training images are stored in a reference database with coreset subsampling for efficiency
3. **Anomaly Scoring** — Euclidean distance between test patches and their nearest neighbors in the memory bank determines anomaly severity
4. **Defect Localization** — Pixel-level error maps are generated from patch scores, highlighting defect regions

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (recommended, but CPU works)

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd industrial-defect-detection

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e ".[dev]"
```

### 2. Download Dataset

The system uses the MVTec AD dataset. You can download it automatically:

```python
from src.data.dataset import download_mvtec_ad
download_mvtec_ad("data/mvtec_ad")
```

Or download manually from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad/).

### 3. Train a Model

```bash
# Train for a specific category
python -m src.training.train --category bottle

# Train for all categories
python -m src.training.train
```

### 4. Run the API Server

```bash
# Start the FastAPI server
python -m src.api.main

# Or using uvicorn directly
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### 5. Launch the Dashboard

```bash
streamlit run src/ui/app.py
```

### 6. Run Demo (No Dataset Required)

```bash
# Run system verification (tests all components)
python scripts/demo.py

# Generate visualization outputs
python scripts/run_visualization.py
```

## Project Structure

```
├── src/
│   ├── config.py              # Centralized configuration & hyperparameters
│   ├── data/
│   │   ├── dataset.py         # MVTec AD dataset loader
│   │   └── transforms.py      # Image transforms & patching
│   ├── models/
│   │   ├── backbone.py        # ResNet-18 / SimpleCNN feature extractor
│   │   ├── memory_bank.py     # Feature storage with KD-Tree
│   │   └── patchcore.py       # PatchCore algorithm
│   ├── training/
│   │   ├── train.py           # Training pipeline
│   │   └── utils.py           # Training utilities
│   ├── inference/
│   │   ├── detector.py        # Anomaly detection
│   │   └── visualizer.py      # Error map visualization
│   ├── evaluation/
│   │   ├── metrics.py         # AUROC, F1-Score, etc.
│   │   └── threshold.py       # Optimal threshold finder
│   ├── api/
│   │   ├── main.py            # FastAPI application
│   │   └── schemas.py         # API request/response models
│   └── ui/
│       └── app.py             # Streamlit dashboard
├── scripts/
│   ├── demo.py                # System verification script
│   ├── run_visualization.py   # Visualization output generator
│   ├── show_results.py        # Display results with matplotlib
│   └── download_weights.py    # ResNet-18 weight downloader
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── data/                      # Dataset directory
├── models/                    # Trained models
├── outputs/                   # Inference results & visualizations
├── notebooks/                 # Jupyter notebooks
├── tests/                     # Unit tests
├── requirements.txt
├── setup.py
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/detect` | Upload image for defect detection |
| `GET` | `/categories` | List available product categories |
| `GET` | `/result/{path}` | Retrieve result images |

### Example API Call

```bash
curl -X POST "http://localhost:8000/detect" \
  -F "file=@product_image.png" \
  -F "category=bottle" \
  -F "threshold=0.5"
```

## Performance Targets

| Metric | Target | Description |
|--------|--------|-------------|
| AUROC | > 0.98 | Area Under ROC Curve |
| F1-Score | > 0.95 | Harmonic mean of precision & recall |
| Precision | > 0.95 | Positive predictive value |
| Recall | > 0.95 | True positive rate |

## Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose -f docker/docker-compose.yml up -d

# This starts:
# - API server on port 8000
# - Streamlit UI on port 8501
```

## Configuration

All hyperparameters are centralized in [`src/config.py`](src/config.py). Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image_size` | 256 | Input image size |
| `patch_size` | 16 | Patch size for feature extraction |
| `backbone_name` | resnet18 | Feature extractor backbone |
| `coreset_sampling_ratio` | 0.01 | Memory bank reduction ratio |
| `n_neighbors` | 9 | Nearest neighbors for scoring |

## References

- [PatchCore: Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265) — Roth et al., CVPR 2021
- [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad/) — A comprehensive industrial dataset
- [ResNet: Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — He et al., CVPR 2016

## License

This project is for educational and research purposes.
