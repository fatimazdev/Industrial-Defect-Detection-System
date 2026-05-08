"""
Configuration module for Industrial Defect Detection System.

All hyperparameters and settings are centralized here for easy tuning.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class DataConfig:
    """Data-related configuration."""

    # Dataset
    dataset_name: str = "mvtec_ad"
    data_root: str = "data/mvtec_ad"
    download: bool = True

    # Image dimensions
    image_size: int = 256
    patch_size: int = 16
    stride: int = 16  # Non-overlapping patches (stride == patch_size)

    # Categories to train on (None = all categories)
    categories: Optional[List[str]] = None

    # Standard normalization for ImageNet-pretrained models
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    # Backbone
    backbone_name: str = "resnet18"
    pretrained: bool = True
    output_layers: List[str] = field(
        default_factory=lambda: ["layer2", "layer3"]
    )

    # Feature dimensions (auto-computed for ResNet-18)
    # layer2: 128 channels, layer3: 256 channels
    feature_channels: List[int] = field(default_factory=lambda: [128, 256])

    # Backbone mode: "auto" (try pretrained, fallback to simple), "pretrained", "simple"
    backbone_mode: str = "auto"

    # Device
    device: str = "cuda"  # "cuda" or "cpu"


@dataclass
class MemoryBankConfig:
    """Memory bank configuration."""

    # Sampling ratio for coreset reduction (1.0 = use all features)
    # Lower values = faster inference but potentially lower accuracy
    coreset_sampling_ratio: float = 0.01

    # Nearest neighbors to retrieve during inference
    n_neighbors: int = 9

    # KD-Tree parameters
    kd_tree_leaf_size: int = 40


@dataclass
class TrainingConfig:
    """Training (feature extraction) configuration."""

    batch_size: int = 32
    num_workers: int = 4
    shuffle: bool = False  # No need to shuffle for feature extraction
    pin_memory: bool = True


@dataclass
class InferenceConfig:
    """Inference configuration."""

    batch_size: int = 1
    num_workers: int = 0

    # Normalization method for anomaly scores
    # Options: "minmax", "quantile", "none"
    score_normalization: str = "minmax"


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""

    # Metrics
    auroc: bool = True
    f1_score: bool = True
    precision: bool = True
    recall: bool = True

    # Threshold search
    threshold_step: float = 0.01


@dataclass
class APIConfig:
    """API server configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    max_upload_size: int = 10 * 1024 * 1024  # 10 MB


@dataclass
class UIConfig:
    """Streamlit UI configuration."""

    page_title: str = "Industrial Defect Detection System"
    page_icon: str = "🏭"
    layout: str = "wide"


@dataclass
class PathConfig:
    """File path configuration."""

    # Model and memory bank save/load paths
    model_dir: str = "models"
    memory_bank_path: str = "models/memory_bank.pkl"
    checkpoint_path: str = "models/checkpoint.pt"

    # Output paths
    output_dir: str = "outputs"
    error_map_dir: str = "outputs/error_maps"
    heatmap_dir: str = "outputs/heatmaps"
    report_dir: str = "outputs/reports"


@dataclass
class Config:
    """Master configuration combining all sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    memory_bank: MemoryBankConfig = field(default_factory=MemoryBankConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    api: APIConfig = field(default_factory=APIConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Random seed for reproducibility
    seed: int = 42


# Global singleton configuration
config = Config()
