# Industrial Defect Detection System - Implementation Plan

## Overview
An unsupervised anomaly detection system using **PatchCore** algorithm for industrial quality inspection. The system detects surface defects (scratches, stains, texture changes) in manufactured parts by learning only from "normal/healthy" samples.

## Tech Stack
- **Python 3.10+** - Core language
- **PyTorch** - Deep learning framework
- **OpenCV** - Image processing
- **Scikit-learn** - Evaluation metrics & utilities
- **NumPy** - Numerical computing
- **FastAPI** - REST API for inference
- **Streamlit** - Interactive dashboard UI
- **Docker** - Containerization
- **Git** - Version control

## Project Structure

```
Face & Emotion Recognition/
├── data/                           # Dataset directory
│   └── mvtec_ad/                   # MVTec AD dataset (downloaded here)
├── src/
│   ├── config.py                   # Configuration & hyperparameters
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py              # Dataset loader & preprocessing
│   │   └── transforms.py           # Image transformations & patching
│   ├── models/
│   │   ├── __init__.py
│   │   ├── backbone.py             # ResNet-18 feature extractor
│   │   ├── patchcore.py            # PatchCore algorithm implementation
│   │   └── memory_bank.py          # Memory bank (feature storage & KD-Tree)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py                # Training pipeline (feature extraction)
│   │   └── utils.py                # Training utilities
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── detector.py             # Anomaly detection & scoring
│   │   └── visualizer.py           # Error map generation & visualization
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py              # AUROC, F1-Score, Precision, Recall
│   │   └── threshold.py            # Optimal threshold finder
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI application
│   │   └── schemas.py              # Request/Response schemas
│   └── ui/
│       ├── __init__.py
│       └── app.py                  # Streamlit dashboard
├── models/                         # Saved model checkpoints & memory banks
├── outputs/                        # Inference results & visualizations
├── notebooks/
│   └── exploration.ipynb           # Jupyter notebook for experimentation
├── tests/
│   ├── test_detector.py
│   ├── test_patchcore.py
│   └── test_api.py
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
├── setup.py
├── .gitignore
└── README.md
```

## Implementation Steps (Todo List)

### Phase 1: Project Setup & Data Preparation
1. **Initialize project structure** - Create directories, `requirements.txt`, `.gitignore`, `setup.py`
2. **Configuration module** - [`src/config.py`] - All hyperparameters (image size=256, patch size=16, backbone=ResNet-18, etc.)
3. **Data transforms** - [`src/data/transforms.py`] - Normalization, resizing, patching logic
4. **Dataset loader** - [`src/data/dataset.py`] - MVTec AD dataset download & loading

### Phase 2: Core Algorithm Implementation
5. **Backbone model** - [`src/models/backbone.py`] - ResNet-18 with feature extraction from intermediate layers
6. **Memory bank** - [`src/models/memory_bank.py`] - Feature storage with KD-Tree for fast nearest neighbor search
7. **PatchCore algorithm** - [`src/models/patchcore.py`] - Core algorithm: feature extraction, memory bank construction, anomaly scoring

### Phase 3: Training Pipeline
8. **Training utilities** - [`src/training/utils.py`] - Helper functions for training
9. **Training script** - [`src/training/train.py`] - Feature extraction from normal samples, memory bank population

### Phase 4: Inference & Detection
10. **Anomaly detector** - [`src/inference/detector.py`] - Patch-level scoring, distance computation
11. **Visualizer** - [`src/inference/visualizer.py`] - Error map generation, heatmap overlay on original image

### Phase 5: Evaluation
12. **Metrics module** - [`src/evaluation/metrics.py`] - AUROC, F1-Score, Precision, Recall computation
13. **Threshold finder** - [`src/evaluation/threshold.py`] - Optimal threshold determination using validation set

### Phase 6: API & UI
14. **FastAPI application** - [`src/api/main.py`] - REST endpoint for image upload & defect detection
15. **API schemas** - [`src/api/schemas.py`] - Pydantic models for request/response
16. **Streamlit dashboard** - [`src/ui/app.py`] - Interactive UI with image upload, real-time results, report download

### Phase 7: Deployment & Documentation
17. **Docker setup** - [`docker/Dockerfile`] & [`docker/docker-compose.yml`] - Containerization
18. **README** - Project documentation with setup instructions, usage examples, architecture diagram
19. **Tests** - Unit tests for core components

## Architecture Diagram

```mermaid
flowchart TD
    A[MVTec AD Dataset] --> B[Data Preprocessing]
    B --> C[Resize to 256x256]
    C --> D[Split into 16x16 Patches]
    
    subgraph Training Phase
        D --> E[ResNet-18 Feature Extractor]
        E --> F[Extract Feature Embeddings]
        F --> G[Build Memory Bank]
        G --> H[KD-Tree Indexing]
    end
    
    subgraph Inference Phase
        I[Test Image] --> J[Preprocess & Patch]
        J --> K[ResNet-18 Feature Extractor]
        K --> L[Compute Patch Embeddings]
        L --> M[Nearest Neighbor Search in KD-Tree]
        M --> N[Euclidean Distance Scores]
        N --> O[Generate Error Map]
        O --> P[Threshold Comparison]
        P --> Q{Defect Score > Threshold?}
        Q -->|Yes| R[Classify as DEFECTIVE]
        Q -->|No| S[Classify as NORMAL]
    end
    
    subgraph Output
        R --> T[Visualize: Heatmap Overlay]
        S --> T
        T --> U[Return JSON + Image]
    end
    
    subgraph Deployment
        U --> V[FastAPI Endpoint]
        U --> W[Streamlit Dashboard]
    end
```

## Key Design Decisions

1. **PatchCore over other methods**: Handles data scarcity well by building a reference memory bank from only normal samples. No need for defective samples during training.

2. **ResNet-18 backbone**: Optimal balance between speed and accuracy for industrial applications. Feature extraction from intermediate layers (layer2, layer3) captures both fine-grained textures and semantic patterns.

3. **KD-Tree for search**: Reduces nearest neighbor search complexity from O(n) to O(log n), critical for real-time industrial inspection.

4. **Non-overlapping patches**: 16x16 patches balance localization precision with computational efficiency.

5. **MVTec AD dataset**: Industry-standard benchmark for anomaly detection, covering multiple textures and object categories.

## Evaluation Criteria
- **AUROC >= 0.98**: Excellent discrimination between normal and defective samples
- **F1-Score >= 0.95**: Good balance of precision and recall
- **Pixel-level localization**: Error map accurately highlights defect regions
- **Inference time**: < 1 second per image for real-time applicability
