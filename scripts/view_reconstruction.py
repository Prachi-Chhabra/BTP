import torch
import torchvision
from PIL import Image
import os
import argparse

def view_image(image_path: str):
    """Opens and displays an image, printing some stats."""
    if os.path.exists(image_path):
        img = Image.open(image_path)
        print(f"Image found: {image_path}")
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

        print(f"\nTo view the image, open this file:")
        print(f"  {os.path.abspath(image_path)}")
        
        # Try to open it automatically
        try:
            img.show()
        except Exception:
            print("\nCould not open image automatically. Please open it manually.")

    else:
        print(f"Image not found at: {image_path}")
        print("Please check the path and ensure training has run and saved images.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View a reconstruction image.")
    parser.add_argument(
        "image_path",
        type=str,
        nargs='?',
        default="outputs/smoke_test_reconstruction.png",
        help="Path to the reconstruction image to view."
    )
    args = parser.parse_args()
    
    view_image(args.image_path)
