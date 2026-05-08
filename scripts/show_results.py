"""
Display the PatchCore anomaly detection results using matplotlib.
This script shows the results in a popup window.

Usage:
    python scripts/show_results.py
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# CRITICAL: Set interactive backend BEFORE any other imports
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

import numpy as np
import torch
import cv2

print("=" * 65)
print("  PATCHCORE - DISPLAYING RESULTS WITH MATPLOTLIB")
print("=" * 65)
print()

# ──────────────────────────────────────────────
# 1. Imports
# ──────────────────────────────────────────────
print("[1/5] Loading modules...")

from src.config import config
from src.models.backbone import create_backbone
from src.models.patchcore import PatchCore
from src.inference.visualizer import (
    normalize_error_map,
    apply_colormap,
    overlay_heatmap,
)

print("   OK - All modules loaded")
print()

# ──────────────────────────────────────────────
# 2. Set backbone mode to 'simple'
# ──────────────────────────────────────────────
print("[2/5] Setting up SimpleCNN backbone...")
config.model.backbone_mode = "simple"
config.memory_bank.coreset_sampling_ratio = 0.5
print("   OK")
print()

# ──────────────────────────────────────────────
# 3. Create synthetic data and train
# ──────────────────────────────────────────────
print("[3/5] Creating synthetic data and training...")

torch.manual_seed(42)
np.random.seed(42)

num_train = 10
train_images = torch.rand(num_train, 3, 64, 64) * 0.3 + 0.35
train_images = train_images.clamp(0, 1)

class DictDataset(torch.utils.data.Dataset):
    def __init__(self, tensors):
        self.tensors = tensors
    def __len__(self):
        return len(self.tensors)
    def __getitem__(self, idx):
        return {"image": self.tensors[idx]}

train_loader = torch.utils.data.DataLoader(
    DictDataset(train_images), batch_size=2, shuffle=True
)

model = PatchCore(backbone=create_backbone(device="cpu"), device="cpu")
model.fit(train_loader)
print(f"   Memory bank: {model.memory_bank.size} features")
print()

# ──────────────────────────────────────────────
# 4. Create test images and run inference
# ──────────────────────────────────────────────
print("[4/5] Running inference on test images...")

normal_test = torch.ones(3, 64, 64) * 0.5
normal_test += torch.randn(3, 64, 64) * 0.02
normal_test = normal_test.clamp(0, 1)

defective_test = torch.ones(3, 64, 64) * 0.5
defective_test += torch.randn(3, 64, 64) * 0.02
defective_test[:, 24:40, 24:40] = 0.9
defective_test = defective_test.clamp(0, 1)

normal_score, normal_error = model.predict(normal_test)
defect_score, defect_error = model.predict(defective_test)

print(f"   Normal image score:    {normal_score:.4f}")
print(f"   Defective image score: {defect_score:.4f}")
print(f"   Defect detected: {defect_score > normal_score}")
print()

# ──────────────────────────────────────────────
# 5. Display results with matplotlib
# ──────────────────────────────────────────────
print("[5/5] Displaying results with matplotlib...")
print("   (A popup window will appear - close it to exit)")
print()

def tensor_to_numpy(t):
    arr = t.permute(1, 2, 0).numpy()
    arr = (arr * 255).astype(np.uint8)
    return arr

img_normal_np = tensor_to_numpy(normal_test)
img_defect_np = tensor_to_numpy(defective_test)

norm_normal = normalize_error_map(normal_error, method="minmax")
norm_defect = normalize_error_map(defect_error, method="minmax")

heatmap_normal = apply_colormap(norm_normal, colormap=cv2.COLORMAP_JET)
heatmap_defect = apply_colormap(norm_defect, colormap=cv2.COLORMAP_JET)

h, w = img_normal_np.shape[:2]
heatmap_normal = cv2.resize(heatmap_normal, (w, h), interpolation=cv2.INTER_LINEAR)
heatmap_defect = cv2.resize(heatmap_defect, (w, h), interpolation=cv2.INTER_LINEAR)

overlay_normal = overlay_heatmap(img_normal_np, heatmap_normal, alpha=0.4)
overlay_defect = overlay_heatmap(img_defect_np, heatmap_defect, alpha=0.4)

# Create figure
fig = plt.figure(figsize=(16, 10))
fig.suptitle("PatchCore Anomaly Detection - Results", fontsize=16, fontweight="bold", y=0.98)

# Row 1: Normal
ax1 = plt.subplot(2, 4, 1)
ax1.imshow(img_normal_np)
ax1.set_title(f"Normal Image\nScore: {normal_score:.4f}", fontsize=11, fontweight="bold")
ax1.axis("off")

ax2 = plt.subplot(2, 4, 2)
im2 = ax2.imshow(norm_normal, cmap="jet", vmin=0, vmax=1)
ax2.set_title("Normal - Error Map", fontsize=11, fontweight="bold")
ax2.axis("off")
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

ax3 = plt.subplot(2, 4, 3)
ax3.imshow(cv2.cvtColor(overlay_normal, cv2.COLOR_BGR2RGB))
ax3.set_title("Normal - Heatmap Overlay", fontsize=11, fontweight="bold")
ax3.axis("off")

ax4 = plt.subplot(2, 4, 4)
ax4.imshow(np.zeros_like(norm_normal), cmap="Reds", vmin=0, vmax=1)
ax4.set_title("Normal - No Defects", fontsize=11, fontweight="bold")
ax4.axis("off")

# Row 2: Defective
ax5 = plt.subplot(2, 4, 5)
ax5.imshow(img_defect_np)
ax5.set_title(f"Defective Image\nScore: {defect_score:.4f}", fontsize=11, fontweight="bold", color="red")
ax5.axis("off")

ax6 = plt.subplot(2, 4, 6)
im6 = ax6.imshow(norm_defect, cmap="jet", vmin=0, vmax=1)
ax6.set_title("Defective - Error Map", fontsize=11, fontweight="bold", color="red")
ax6.axis("off")
plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)

ax7 = plt.subplot(2, 4, 7)
ax7.imshow(cv2.cvtColor(overlay_defect, cv2.COLOR_BGR2RGB))
ax7.set_title("Defective - Heatmap Overlay", fontsize=11, fontweight="bold", color="red")
ax7.axis("off")

binary_defect = (norm_defect > 0.5).astype(np.uint8)
ax8 = plt.subplot(2, 4, 8)
ax8.imshow(binary_defect, cmap="Reds", vmin=0, vmax=1)
ax8.set_title("Defect Mask (threshold=0.5)", fontsize=11, fontweight="bold", color="red")
ax8.axis("off")

plt.tight_layout()
plt.subplots_adjust(top=0.92)

print("   Displaying figure... (close the window to exit)")
plt.show()
print()
print("=" * 65)
print("  DONE!")
print("=" * 65)
