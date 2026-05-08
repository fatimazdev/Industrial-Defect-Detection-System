"""
Run the full PatchCore synthetic pipeline and save visualization outputs.
All output images are saved to the 'outputs/' folder for easy viewing.

Usage:
    python scripts/run_visualization.py
"""

import sys
import os
import numpy as np
import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Create output directory
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("  PATCHCORE - VISUALIZATION OUTPUT GENERATOR")
print("=" * 65)
print()
print(f"Output directory: {OUTPUT_DIR}")
print()

# ──────────────────────────────────────────────
# 1. Imports
# ──────────────────────────────────────────────
print("[1/6] Loading modules...")

from src.config import config
from src.models.backbone import create_backbone, SimpleCNN
from src.models.memory_bank import MemoryBank
from src.models.patchcore import PatchCore
from src.inference.visualizer import (
    normalize_error_map,
    apply_colormap,
    overlay_heatmap,
    generate_visualization,
    save_error_map,
)
from src.data.transforms import extract_patches, reconstruct_from_patches

print("   OK - All modules loaded")
print()

# ──────────────────────────────────────────────
# 2. Set backbone mode to 'simple' (no ResNet-18 needed)
# ──────────────────────────────────────────────
print("[2/6] Setting up SimpleCNN backbone...")
config.model.backbone_mode = "simple"
print(f"   Backbone mode: {config.model.backbone_mode}")
print()

# ──────────────────────────────────────────────
# 3. Create synthetic training data
# ──────────────────────────────────────────────
print("[3/6] Creating synthetic training data...")

# Generate 10 synthetic "normal" images (random noise with low variance)
torch.manual_seed(42)
np.random.seed(42)
num_train = 10
train_images = torch.rand(num_train, 3, 64, 64) * 0.3 + 0.35  # centered around 0.5
train_images = train_images.clamp(0, 1)
print(f"   Generated {num_train} synthetic normal images: {train_images.shape}")

# Create a dataset that yields dicts with "image" key (as expected by PatchCore.fit)
class DictDataset(torch.utils.data.Dataset):
    def __init__(self, tensors):
        self.tensors = tensors
    def __len__(self):
        return len(self.tensors)
    def __getitem__(self, idx):
        return {"image": self.tensors[idx]}

train_dataset = DictDataset(train_images)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=2, shuffle=True)
print()

# ──────────────────────────────────────────────
# 4. Initialize PatchCore and train
# ──────────────────────────────────────────────
print("[4/6] Initializing PatchCore with SimpleCNN backbone...")

model = PatchCore(
    backbone=create_backbone(device="cpu"),
    device="cpu",
)

print(f"   Backbone type: {type(model.backbone).__name__}")
print(f"   Feature dims: {model.backbone.feature_dims}")
total_dim = sum(model.backbone.feature_dims.values())
print(f"   Total feature dimension: {total_dim}")

print("   Training on synthetic data...")
# Increase coreset ratio for better results with synthetic data
config.memory_bank.coreset_sampling_ratio = 0.5
model.fit(train_loader)
print(f"   Memory bank: {model.memory_bank.size} features, KD-Tree built")
print()

# ──────────────────────────────────────────────
# 5. Create test images and run inference
# ──────────────────────────────────────────────
print("[5/6] Creating test images and running inference...")

# Normal test image
normal_test = torch.ones(3, 64, 64) * 0.5
normal_test += torch.randn(3, 64, 64) * 0.02
normal_test = normal_test.clamp(0, 1)

# Defective test image (with bright patch in center)
defective_test = torch.ones(3, 64, 64) * 0.5
defective_test += torch.randn(3, 64, 64) * 0.02
defective_test[:, 24:40, 24:40] = 0.9  # synthetic defect
defective_test = defective_test.clamp(0, 1)

# Run inference
normal_score, normal_error = model.predict(normal_test)
defect_score, defect_error = model.predict(defective_test)

print(f"   Normal image score:    {normal_score:.4f}")
print(f"   Defective image score: {defect_score:.4f}")
print(f"   Defect detected: {defect_score > normal_score}")
print()

# ──────────────────────────────────────────────
# 6. Generate and save all visualizations
# ──────────────────────────────────────────────
print("[6/6] Generating and saving visualizations...")

# Helper: convert tensor to numpy uint8 image
def tensor_to_numpy(t):
    arr = t.permute(1, 2, 0).numpy()
    arr = (arr * 255).astype(np.uint8)
    return arr

img_normal_np = tensor_to_numpy(normal_test)
img_defect_np = tensor_to_numpy(defective_test)

# --- 6a. Normalize error maps ---
norm_normal = normalize_error_map(normal_error, method="minmax")
norm_defect = normalize_error_map(defect_error, method="minmax")

# --- 6b. Apply colormaps ---
import cv2
heatmap_normal = apply_colormap(norm_normal, colormap=cv2.COLORMAP_JET)
heatmap_defect = apply_colormap(norm_defect, colormap=cv2.COLORMAP_JET)

# Resize heatmaps to match image dimensions
h, w = img_normal_np.shape[:2]
heatmap_normal_resized = cv2.resize(heatmap_normal, (w, h), interpolation=cv2.INTER_LINEAR)
heatmap_defect_resized = cv2.resize(heatmap_defect, (w, h), interpolation=cv2.INTER_LINEAR)

# --- 6c. Overlay heatmaps on images ---
overlay_normal = overlay_heatmap(img_normal_np, heatmap_normal_resized, alpha=0.4)
overlay_defect = overlay_heatmap(img_defect_np, heatmap_defect_resized, alpha=0.4)

# --- 6d. Save individual images ---

# Normal image
cv2.imwrite(os.path.join(OUTPUT_DIR, "01_normal_image.png"), cv2.cvtColor(img_normal_np, cv2.COLOR_RGB2BGR))
print("   Saved: 01_normal_image.png")

# Defective image
cv2.imwrite(os.path.join(OUTPUT_DIR, "02_defective_image.png"), cv2.cvtColor(img_defect_np, cv2.COLOR_RGB2BGR))
print("   Saved: 02_defective_image.png")

# Normal heatmap
cv2.imwrite(os.path.join(OUTPUT_DIR, "03_normal_heatmap.png"), heatmap_normal_resized)
print("   Saved: 03_normal_heatmap.png")

# Defect heatmap
cv2.imwrite(os.path.join(OUTPUT_DIR, "04_defect_heatmap.png"), heatmap_defect_resized)
print("   Saved: 04_defect_heatmap.png")

# Normal overlay
cv2.imwrite(os.path.join(OUTPUT_DIR, "05_normal_overlay.png"), overlay_normal)
print("   Saved: 05_normal_overlay.png")

# Defect overlay
cv2.imwrite(os.path.join(OUTPUT_DIR, "06_defect_overlay.png"), overlay_defect)
print("   Saved: 06_defect_overlay.png")

# Error map (raw)
save_error_map(normal_error, os.path.join(OUTPUT_DIR, "07_normal_error_map.png"))
print("   Saved: 07_normal_error_map.png")

save_error_map(defect_error, os.path.join(OUTPUT_DIR, "08_defect_error_map.png"))
print("   Saved: 08_defect_error_map.png")

# --- 6e. Generate composite visualization grids ---

# Normal image visualization
vis_normal = generate_visualization(
    image=img_normal_np,
    error_map=normal_error,
    anomaly_score=normal_score,
    save_path=os.path.join(OUTPUT_DIR, "09_normal_visualization_grid.png"),
)
print("   Saved: 09_normal_visualization_grid.png")

# Defective image visualization
vis_defect = generate_visualization(
    image=img_defect_np,
    error_map=defect_error,
    anomaly_score=defect_score,
    threshold=0.5,
    save_path=os.path.join(OUTPUT_DIR, "10_defect_visualization_grid.png"),
)
print("   Saved: 10_defect_visualization_grid.png")

# --- 6f. Save side-by-side comparison ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Row 1: Normal
axes[0, 0].imshow(img_normal_np)
axes[0, 0].set_title(f"Normal Image\nScore: {normal_score:.4f}", fontsize=11)
axes[0, 0].axis("off")

axes[0, 1].imshow(cv2.cvtColor(overlay_normal, cv2.COLOR_BGR2RGB))
axes[0, 1].set_title("Normal - Heatmap Overlay", fontsize=11)
axes[0, 1].axis("off")

axes[0, 2].imshow(norm_normal, cmap="jet", vmin=0, vmax=1)
axes[0, 2].set_title("Normal - Error Map", fontsize=11)
axes[0, 2].axis("off")

# Row 2: Defective
axes[1, 0].imshow(img_defect_np)
axes[1, 0].set_title(f"Defective Image\nScore: {defect_score:.4f}", fontsize=11)
axes[1, 0].axis("off")

axes[1, 1].imshow(cv2.cvtColor(overlay_defect, cv2.COLOR_BGR2RGB))
axes[1, 1].set_title("Defective - Heatmap Overlay", fontsize=11)
axes[1, 1].axis("off")

axes[1, 2].imshow(norm_defect, cmap="jet", vmin=0, vmax=1)
axes[1, 2].set_title("Defective - Error Map", fontsize=11)
axes[1, 2].axis("off")

plt.suptitle("PatchCore Anomaly Detection - Normal vs Defective Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "11_comparison_grid.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 11_comparison_grid.png")

print()
print("=" * 65)
print("  ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("=" * 65)
print()
print(f"  Output folder: {OUTPUT_DIR}")
print()
print("  Files saved:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    fpath = os.path.join(OUTPUT_DIR, f)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"    {f} ({size_kb:.1f} KB)")
print()
print("  Open the 'outputs' folder and double-click any PNG file to view it.")
