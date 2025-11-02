import os
import json
from PIL import Image
from torch.utils.data import Dataset
from glob import glob

class ImageNetCaptionDataset(Dataset):
    """
    Dataset to load ImageNet-256 images and their corresponding
    pre-computed text captions.
    
    Fulfills requirement (A) for precomputed captions.
    """
    def __init__(self, 
                 root_dir: str, 
                 captions_file: str, 
                 transform=None, 
                 captioner=None):
        self.root_dir = root_dir
        self.transform = transform
        self.captioner = captioner # Optional fallback captioner
        
        # Find all images
        self.image_paths = glob(os.path.join(root_dir, "**/*.JPEG"), recursive=True)
        
        # Load captions
        if not os.path.exists(captions_file):
            print(f"Warning: Captions file not found at {captions_file}.")
            print("Please run scripts/prepare_captions.py first.")
            print("Using on-the-fly captioner as a slow fallback.")
            self.captions = {}
        else:
            with open(captions_file, 'r') as f:
                self.captions = json.load(f)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            # Get caption
            img_filename = os.path.basename(img_path)
            caption = self.captions.get(img_filename)
            
            if caption is None:
                if self.captioner:
                    print(f"Warning: No caption for {img_filename}. Generating on-the-fly.")
                    caption = self.captioner.caption(image)
                else:
                    caption = "an image" # Default fallback
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
                
            return {
                "image": image,
                "caption": caption,
                "filename": img_filename
            }
        
        except Exception as e:
            print(f"Error loading data at index {idx} (path: {img_path}): {e}")
            # Return a dummy item or skip
            return self.__getitem__((idx + 1) % len(self))