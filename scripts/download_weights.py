"""
Download ResNet-18 pretrained weights for the PatchCore anomaly detection project.

Usage:
    python scripts/download_weights.py

This script downloads the ResNet-18 weights from PyTorch's official repository.
If you are in Iran or a region with internet restrictions, you may need to:
1. Use a VPN/proxy before running this script
2. Or manually download the file from:
   https://download.pytorch.org/models/resnet18-f37072fd.pth
   And save it to:
   C:\Users\fatima\.cache\torch\hub\checkpoints\resnet18-f37072fd.pth
"""

import os
import torch
import urllib.request
import ssl

# Disable SSL verification (sometimes helps with connection issues)
ssl._create_default_https_context = ssl._create_unverified_context

CACHE_DIR = os.path.expanduser("~/.cache/torch/hub/checkpoints")
WEIGHT_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHT_PATH = os.path.join(CACHE_DIR, "resnet18-f37072fd.pth")


def download_with_progress(url, save_path):
    """Download a file with a progress bar."""
    def report_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size / (1024 * 1024)
        total = total_size / (1024 * 1024) if total_size > 0 else 0
        print(f"\r  Downloaded: {downloaded:.1f} MB / {total:.1f} MB", end="")

    print(f"Downloading ResNet-18 weights from:\n  {url}")
    print(f"Saving to:\n  {save_path}")
    print()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    try:
        urllib.request.urlretrieve(url, save_path, reporthook=report_hook)
        print("\n\n✅ Download completed successfully!")
        return True
    except Exception as e:
        print(f"\n\n❌ Download failed: {e}")
        print()
        print("Trying alternative method with torch.hub...")
        return False


def download_with_torch():
    """Try downloading using torch.hub."""
    try:
        print("Attempting download via torch.hub...")
        model = torch.hub.load("pytorch/vision:v0.10.0", "resnet18", weights=None)
        print("✅ ResNet-18 loaded successfully via torch.hub!")
        return True
    except Exception as e:
        print(f"❌ torch.hub download failed: {e}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("  ResNet-18 Weight Downloader")
    print("  For PatchCore Anomaly Detection Project")
    print("=" * 60)
    print()

    # Check if already downloaded
    if os.path.exists(WEIGHT_PATH):
        file_size = os.path.getsize(WEIGHT_PATH) / (1024 * 1024)
        print(f"✅ Weights already exist at:\n  {WEIGHT_PATH}")
        print(f"  File size: {file_size:.1f} MB")
    else:
        # Try direct download first
        success = download_with_progress(WEIGHT_URL, WEIGHT_PATH)

        # If direct download failed, try torch.hub
        if not success:
            success = download_with_torch()

        if not success:
            print()
            print("=" * 60)
            print("  ❌ All download methods failed.")
            print()
            print("  This is likely due to internet restrictions.")
            print("  Please use a VPN and try again, or manually")
            print("  download the file from:")
            print("    https://download.pytorch.org/models/resnet18-f37072fd.pth")
            print()
            print("  And save it to:")
            print(f"    {WEIGHT_PATH}")
            print("=" * 60)
