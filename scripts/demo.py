"""
Demo script to verify the PatchCore Industrial Defect Detection project works correctly.
This script tests all components that do NOT require downloading ResNet-18 weights.

Usage:
    python scripts/demo.py
"""

import sys
import os
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SEP = "=" * 65
print(SEP)
print("  PATCHCORE ANOMALY DETECTION - SYSTEM VERIFICATION")
print(SEP)
print()

# ──────────────────────────────────────────────
# 1. Check Python & Package Versions
# ──────────────────────────────────────────────
print("[1/7] Checking package versions...")
try:
    import torch
    print(f"   OK - PyTorch: {torch.__version__}")
except ImportError:
    print("   FAIL - PyTorch not installed!")
    sys.exit(1)

try:
    import cv2
    print(f"   OK - OpenCV: {cv2.__version__}")
except ImportError:
    print("   FAIL - OpenCV not installed!")
    sys.exit(1)

try:
    import sklearn
    print(f"   OK - scikit-learn: {sklearn.__version__}")
except ImportError:
    print("   FAIL - scikit-learn not installed!")
    sys.exit(1)

try:
    import matplotlib
    print(f"   OK - matplotlib: {matplotlib.__version__}")
except ImportError:
    print("   FAIL - matplotlib not installed!")
    sys.exit(1)

try:
    import fastapi
    print(f"   OK - FastAPI: {fastapi.__version__}")
except ImportError:
    print("   FAIL - FastAPI not installed!")
    sys.exit(1)

try:
    import streamlit
    print(f"   OK - Streamlit: {streamlit.__version__}")
except ImportError:
    print("   FAIL - Streamlit not installed!")
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 2. Test Configuration
# ──────────────────────────────────────────────
print("[2/7] Testing configuration module...")
try:
    from src.config import (
        DataConfig, ModelConfig, MemoryBankConfig,
        TrainingConfig, InferenceConfig, PathConfig
    )
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    mem_cfg = MemoryBankConfig()
    train_cfg = TrainingConfig()
    infer_cfg = InferenceConfig()
    path_cfg = PathConfig()

    assert data_cfg.image_size == 256
    assert data_cfg.patch_size == 16
    assert model_cfg.backbone_name == "resnet18"
    assert mem_cfg.coreset_sampling_ratio == 0.01
    assert mem_cfg.n_neighbors == 9

    print(f"   OK - DataConfig: image_size={data_cfg.image_size}, patch_size={data_cfg.patch_size}")
    print(f"   OK - ModelConfig: backbone={model_cfg.backbone_name}")
    print(f"   OK - MemoryBankConfig: coreset_sampling_ratio={mem_cfg.coreset_sampling_ratio}, n_neighbors={mem_cfg.n_neighbors}")
    print(f"   OK - PathConfig: model_dir={path_cfg.model_dir}")
except Exception as e:
    print(f"   FAIL - Configuration error: {e}")
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 3. Test Data Transforms
# ──────────────────────────────────────────────
print("[3/7] Testing data transforms...")
try:
    from src.data.transforms import (
        get_train_transforms, get_test_transforms,
        extract_patches, reconstruct_from_patches,
        normalize_image, denormalize_image
    )

    # Create a dummy image
    dummy_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)

    # Test transforms
    train_transform = get_train_transforms()
    test_transform = get_test_transforms()
    print(f"   OK - Train transforms: {train_transform}")
    print(f"   OK - Test transforms: {test_transform}")

    # Test patch extraction (requires torch tensor of shape C, H, W)
    import torch
    dummy_tensor = torch.from_numpy(dummy_image).permute(2, 0, 1).float() / 255.0
    patches = extract_patches(dummy_tensor, patch_size=16, stride=16)
    print(f"   OK - extract_patches: shape={list(patches.shape)}")
    assert patches.shape[-1] == 16 and patches.shape[-2] == 16, "Patch size mismatch"

    # Test reconstruction (expects flat features: num_patches, feature_dim)
    # Flatten patches from (num_patches, C, 16, 16) to (num_patches, C*16*16)
    flat_patches = patches.view(patches.shape[0], -1)
    reconstructed = reconstruct_from_patches(flat_patches, image_size=256, patch_size=16, stride=16)
    print(f"   OK - reconstruct_from_patches: shape={list(reconstructed.shape)}")

    # Test normalization (numpy input -> numpy output)
    normalized = normalize_image(dummy_image)
    print(f"   OK - normalize_image (numpy): range=[{normalized.min():.2f}, {normalized.max():.2f}]")

    # Test denormalize (tensor input -> tensor output)
    normalized_tensor = torch.from_numpy(dummy_image).permute(2, 0, 1).float() / 255.0
    normalized_tensor = (normalized_tensor - 0.5) / 0.5  # simulate normalized
    denormalized = denormalize_image(normalized_tensor)
    print(f"   OK - denormalize_image (tensor): range=[{denormalized.min():.2f}, {denormalized.max():.2f}]")

except Exception as e:
    print(f"   FAIL - Transforms error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 4. Test Memory Bank
# ──────────────────────────────────────────────
print("[4/7] Testing Memory Bank (KD-Tree)...")
try:
    from src.models.memory_bank import MemoryBank

    # Create memory bank
    mem_bank = MemoryBank()
    print(f"   OK - MemoryBank created (empty)")

    # Add random features
    n_features = 100
    feature_dim = 384
    features = np.random.randn(n_features, feature_dim).astype(np.float32)
    mem_bank.add_features(features)
    print(f"   OK - Added {n_features} features with dim={feature_dim}")
    assert mem_bank.features.shape == (n_features, feature_dim), "Feature shape mismatch"

    # Build KD-Tree index
    mem_bank.build_index()
    print(f"   OK - KD-Tree index built")

    # Search
    query = np.random.randn(1, feature_dim).astype(np.float32)
    distances, indices = mem_bank.search(query, k=3)
    print(f"   OK - KD-Tree search: distances={distances[0].tolist()}")
    assert distances.shape == (1, 3), "Search result shape mismatch"

    # Coreset subsampling
    mem_bank.coreset_subsample(ratio=0.5)
    print(f"   OK - Coreset subsampling (50%): {len(mem_bank.features)} features remaining")

    # Save and load
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        temp_path = f.name
    mem_bank.save(temp_path)
    print(f"   OK - MemoryBank saved to {temp_path}")

    loaded = MemoryBank.load(temp_path)
    print(f"   OK - MemoryBank loaded: {len(loaded.features)} features")
    os.unlink(temp_path)

except Exception as e:
    print(f"   FAIL - Memory Bank error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 5. Test Visualizer
# ──────────────────────────────────────────────
print("[5/7] Testing Visualizer...")
try:
    from src.inference.visualizer import (
        normalize_error_map, apply_colormap,
        overlay_heatmap, generate_visualization,
        save_error_map
    )

    # Create dummy error map
    error_map = np.random.rand(64, 64).astype(np.float32)

    # Test normalize
    normalized = normalize_error_map(error_map, method="minmax")
    print(f"   OK - normalize_error_map (minmax): range=[{normalized.min():.4f}, {normalized.max():.4f}]")
    assert 0.0 <= normalized.min() and normalized.max() <= 1.0, "Normalization range error"

    normalized_q = normalize_error_map(error_map, method="quantile")
    print(f"   OK - normalize_error_map (quantile): range=[{normalized_q.min():.4f}, {normalized_q.max():.4f}]")

    # Test colormap
    colored = apply_colormap(normalized, colormap=cv2.COLORMAP_JET)
    print(f"   OK - apply_colormap: shape={colored.shape}")

    # Test overlay (heatmap must be BGR colored map matching image dimensions)
    dummy_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    error_map_resized = cv2.resize(normalized, (256, 256))
    heatmap_colored = apply_colormap(error_map_resized, colormap=cv2.COLORMAP_JET)
    overlay = overlay_heatmap(dummy_image, heatmap_colored, alpha=0.5)
    print(f"   OK - overlay_heatmap: shape={overlay.shape}")

    # Test generate_visualization
    vis_image = generate_visualization(
        image=dummy_image,
        error_map=cv2.resize(normalized, (256, 256)),
        anomaly_score=0.75,
        threshold=0.5
    )
    print(f"   OK - generate_visualization: shape={vis_image.shape}")

    # Test save_error_map
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        temp_path = f.name
    save_error_map(error_map, temp_path)
    file_size = os.path.getsize(temp_path)
    print(f"   OK - save_error_map: saved ({file_size} bytes)")
    os.unlink(temp_path)

except Exception as e:
    print(f"   FAIL - Visualizer error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 6. Test Metrics & Threshold
# ──────────────────────────────────────────────
print("[6/7] Testing Evaluation Metrics...")
try:
    from src.evaluation.metrics import (
        compute_auroc, compute_optimal_threshold,
        compute_all_metrics, print_metrics_report
    )
    from src.evaluation.threshold import ThresholdFinder

    # Create dummy scores and labels
    np.random.seed(42)
    n_samples = 200
    y_true = np.concatenate([np.zeros(150), np.ones(50)])  # 150 normal, 50 defective
    y_score = np.concatenate([
        np.random.normal(0.1, 0.05, 150),  # Normal: low scores
        np.random.normal(0.7, 0.15, 50),   # Defective: high scores
    ])

    # Test AUROC
    auroc = compute_auroc(y_true, y_score)
    print(f"   OK - compute_auroc: {auroc:.4f}")
    assert auroc > 0.9, f"AUROC should be > 0.9, got {auroc}"

    # Test optimal threshold
    opt_threshold, opt_f1, opt_youden = compute_optimal_threshold(y_true, y_score)
    print(f"   OK - compute_optimal_threshold: {opt_threshold:.4f} (F1={opt_f1:.4f}, Youden={opt_youden:.4f})")

    # Test all metrics
    y_pred = (y_score >= opt_threshold).astype(int)
    metrics = compute_all_metrics(y_true, y_pred, y_score)
    print(f"   OK - compute_all_metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"      {key}: {value:.4f}")
        else:
            print(f"      {key}: {value}")

    # Test ThresholdFinder
    finder = ThresholdFinder()
    finder.fit(y_true, y_score, num_thresholds=50)
    print(f"   OK - ThresholdFinder: fitted with {len(finder.thresholds)} thresholds")

    f1_thresh, f1_val = finder.find_best_by_f1()
    print(f"   OK - find_best_by_f1: threshold={f1_thresh:.4f}, f1={f1_val:.4f}")

    youden_thresh, youden_val = finder.find_best_by_youden()
    print(f"   OK - find_best_by_youden: threshold={youden_thresh:.4f}, youden={youden_val:.4f}")

    summary = finder.get_summary()
    print(f"   OK - get_summary: {len(summary)} methods")

except Exception as e:
    print(f"   FAIL - Metrics error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 7. Test API
# ──────────────────────────────────────────────
print("[7/7] Testing FastAPI application...")
try:
    from src.api.main import app
    from src.api.schemas import DetectionResponse, HealthResponse

    print(f"   OK - FastAPI app created: {app.title} v{app.version}")

    # Check routes
    routes = [route.path for route in app.routes]
    print(f"   OK - Routes: {routes}")
    assert "/health" in routes, "Health endpoint missing"
    assert "/detect" in routes, "Detect endpoint missing"
    assert "/categories" in routes, "Categories endpoint missing"

except Exception as e:
    print(f"   FAIL - API error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# 8. Synthetic End-to-End Pipeline (no weights needed)
# ──────────────────────────────────────────────
print("[8/8] Synthetic end-to-end pipeline (SimpleCNN fallback)...")
try:
    import tempfile
    import torch.nn as nn
    from src.config import config, Config, DataConfig, ModelConfig, MemoryBankConfig, PathConfig
    from src.models.backbone import SimpleCNN, create_backbone
    from src.models.memory_bank import MemoryBank
    from src.models.patchcore import PatchCore
    from src.inference.visualizer import (
        normalize_error_map, apply_colormap, overlay_heatmap,
        generate_visualization, save_error_map
    )

    # Override config to use SimpleCNN mode
    config.model.backbone_mode = "simple"

    # Create synthetic training images (normal = uniform gray)
    print("   Creating synthetic training data...")
    num_train = 5
    train_images = []
    for i in range(num_train):
        img = torch.ones(3, 64, 64) * 0.5  # Gray image
        # Add slight random texture variation
        img += torch.randn(3, 64, 64) * 0.02
        img = img.clamp(0, 1)
        train_images.append(img)
    train_batch = torch.stack(train_images)
    print(f"      {num_train} synthetic normal images: {train_batch.shape}")

    # Create PatchCore model with SimpleCNN backbone
    print("   Initializing PatchCore with SimpleCNN backbone...")
    backbone = create_backbone(device=torch.device("cpu"))
    assert isinstance(backbone, SimpleCNN), "Backbone should be SimpleCNN"
    print(f"      Backbone type: {type(backbone).__name__}")
    print(f"      Feature dims: {backbone.feature_dims}")
    total_dim = backbone.get_total_feature_dim()
    print(f"      Total feature dimension: {total_dim}")

    memory_bank = MemoryBank()
    model = PatchCore(backbone=backbone, memory_bank=memory_bank, device=torch.device("cpu"))

    # Extract features from synthetic training images
    print("   Extracting features from synthetic training images...")
    features = model.extract_features(train_batch)
    print(f"      Extracted features: {features.shape}")

    # Add to memory bank and build index
    model.memory_bank.add_features(features)
    model.memory_bank.coreset_subsample(ratio=0.5)
    model.memory_bank.build_index()
    print(f"      Memory bank: {model.memory_bank.size} features, KD-Tree built")

    # Create synthetic test images (one normal, one defective)
    print("   Creating synthetic test images...")
    normal_test = torch.ones(3, 64, 64) * 0.5
    normal_test += torch.randn(3, 64, 64) * 0.02
    normal_test = normal_test.clamp(0, 1)

    defective_test = torch.ones(3, 64, 64) * 0.5
    defective_test += torch.randn(3, 64, 64) * 0.02
    # Add a synthetic defect: bright patch in center
    defective_test[:, 24:40, 24:40] = 0.9
    defective_test = defective_test.clamp(0, 1)

    # Run inference on both images
    print("   Running inference...")
    normal_score, normal_error = model.predict(normal_test)
    defect_score, defect_error = model.predict(defective_test)
    print(f"      Normal image score: {normal_score:.4f}")
    print(f"      Defective image score: {defect_score:.4f}")
    assert defect_score > normal_score, \
        f"Defective score ({defect_score:.4f}) should be > normal score ({normal_score:.4f})"
    print("      OK: Defective image has higher anomaly score")

    # Generate visualizations
    print("   Generating visualizations...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Normalize error maps
        norm_normal = normalize_error_map(normal_error, method="minmax")
        norm_defect = normalize_error_map(defect_error, method="minmax")

        # Apply colormaps
        import cv2
        heatmap_normal = apply_colormap(norm_normal, colormap=cv2.COLORMAP_JET)
        heatmap_defect = apply_colormap(norm_defect, colormap=cv2.COLORMAP_JET)

        # Convert tensors to numpy for visualization (float32 -> uint8)
        def tensor_to_numpy(t):
            arr = t.permute(1, 2, 0).numpy()
            arr = (arr * 255).astype(np.uint8)  # Convert to uint8 for OpenCV
            return arr

        img_normal_np = tensor_to_numpy(normal_test)
        img_defect_np = tensor_to_numpy(defective_test)

        # Resize heatmaps to match image dimensions
        # (SimpleCNN produces smaller error maps, need upsampling)
        h, w = img_normal_np.shape[:2]
        heatmap_normal = cv2.resize(heatmap_normal, (w, h), interpolation=cv2.INTER_LINEAR)
        heatmap_defect = cv2.resize(heatmap_defect, (w, h), interpolation=cv2.INTER_LINEAR)

        # Overlay heatmaps
        overlay_normal = overlay_heatmap(img_normal_np, heatmap_normal, alpha=0.4)
        overlay_defect = overlay_heatmap(img_defect_np, heatmap_defect, alpha=0.4)

        # Generate visualization grid
        vis = generate_visualization(
            image=img_defect_np,
            error_map=defect_error,
            anomaly_score=defect_score,
            threshold=0.5,
        )
        print(f"      Visualization grid: {vis.shape}")

        # Save error map
        error_path = os.path.join(tmp_dir, "error_map.png")
        save_error_map(defect_error, error_path)
        assert os.path.exists(error_path), "Error map not saved"
        print(f"      Error map saved: {os.path.getsize(error_path)} bytes")

    print("   OK - Synthetic end-to-end pipeline verified")

except Exception as e:
    print(f"   FAIL - Synthetic pipeline error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ──────────────────────────────────────────────
# FINAL RESULT
# ──────────────────────────────────────────────
print(SEP)
print("  ALL 8 TESTS PASSED!")
print()
print("  Summary:")
print("     [1/8] Package versions        OK")
print("     [2/8] Configuration module    OK")
print("     [3/8] Data transforms         OK")
print("     [4/8] Memory Bank (KD-Tree)   OK")
print("     [5/8] Visualizer              OK")
print("     [6/8] Evaluation metrics      OK")
print("     [7/8] FastAPI application     OK")
print("     [8/8] Synthetic pipeline      OK")
print()
print("  The project is fully functional without ResNet-18 weights!")
print("  SimpleCNN fallback works for testing and development.")
print()
print("  To use the real ResNet-18 backbone (better accuracy):")
print("  1. Connect to a VPN/proxy")
print("  2. Run: python scripts/download_weights.py")
print("  3. Set backbone_mode='pretrained' in config or use --backbone-mode pretrained")
print()
print("  To run all unit tests:")
print("  > python -m pytest tests/ -v")
print(SEP)
