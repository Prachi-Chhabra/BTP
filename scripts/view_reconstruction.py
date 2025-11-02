# Simple script to view the reconstruction results
import torch
import torchvision
from PIL import Image
import os

# Check if the reconstruction file exists
recon_path = "outputs/smoke_test_reconstruction.png"

if os.path.exists(recon_path):
    img = Image.open(recon_path)
    print(f"Reconstruction image found: {recon_path}")
    print(f"Image size: {img.size}")
    print(f"Image mode: {img.mode}")
    
    # Display some statistics
    import numpy as np
    img_array = np.array(img)
    print(f"\nPixel value statistics:")
    print(f"  Min: {img_array.min()}")
    print(f"  Max: {img_array.max()}")
    print(f"  Mean: {img_array.mean():.2f}")
    print(f"  Std: {img_array.std():.2f}")
    
    print(f"\nThe image has been saved. Open it to view:")
    print(f"  {os.path.abspath(recon_path)}")
else:
    print(f"Reconstruction image not found at: {recon_path}")
    print("Please run the smoke test first:")
    print("  python scripts/run_smoke_test.py")
