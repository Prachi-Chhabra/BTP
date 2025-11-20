import os
import json
from PIL import Image
from torch.utils.data import Dataset
from glob import glob

class FlickrCaptionDataset(Dataset):
    """
    Dataset to load Flickr images and their corresponding captions.
    
    The Flickr dataset structure:
    - Images: flickr30k_images/*.jpg
    - Captions: results.csv or individual text files (one caption per image)
    
    This dataset loads images from one folder and captions from text files.
    """
    def __init__(self, 
                 images_dir: str, 
                 captions_dir: str, 
                 transform=None,
                 max_samples=None):
        """
        Args:
            images_dir: Path to folder containing images (e.g., 'flickr30k_images')
            captions_dir: Path to folder containing caption text files
            transform: Optional image transforms
            max_samples: Optional limit on number of samples to use
        """
        self.images_dir = images_dir
        self.captions_dir = captions_dir
        self.transform = transform
        
        # Find all images
        self.image_paths = sorted(glob(os.path.join(images_dir, "*.jpg")))
        self.image_paths.extend(sorted(glob(os.path.join(images_dir, "*.jpeg"))))
        self.image_paths.extend(sorted(glob(os.path.join(images_dir, "*.png"))))
        
        if max_samples:
            self.image_paths = self.image_paths[:max_samples]
        
        print(f"Found {len(self.image_paths)} images in {images_dir}")
        
        # Load captions - Flickr typically has multiple captions per image
        # We'll use the first caption for each image
        self.captions = {}
        self._load_captions()
        
        # Filter to only images that have captions
        self.image_paths = [p for p in self.image_paths 
                           if os.path.basename(p) in self.captions]
        
        print(f"Loaded {len(self.image_paths)} images with captions")

    def _load_captions(self):
        """Load captions from text files or CSV."""
                        # Try to load from results.csv or captions.csv if it exists
        csv_path = os.path.join(self.captions_dir, 'results.csv')
        if not os.path.exists(csv_path):
            csv_path = os.path.join(self.captions_dir, 'captions.csv')

        if not os.path.exists(csv_path):
            csv_path = os.path.join(self.captions_dir, 'captions.csv')

        if not os.path.exists(csv_path):
            csv_path = os.path.join(self.captions_dir, 'captions.csv')
        if os.path.exists(csv_path):
            print(f"Loading captions from {csv_path}")
            with open(csv_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            # Skip header
            i = 1
            while i < len(lines):
                line = lines[i].strip()
                if not line:
                    i += 1
                    continue
                
                # Parse: image_name| comment_number| comment
                parts = line.split('|')
                if len(parts) >= 3:
                    img_name = parts[0].strip()
                    comment_num = parts[1].strip()
                    caption = parts[2].strip()
                    
                    # Handle multi-line captions
                    # Continue reading lines until we hit the next image entry
                    i += 1
                    while i < len(lines):
                        next_line = lines[i].strip()
                        # Check if next line is a new entry (starts with image name)
                        if next_line and ('|' in next_line and next_line.split('|')[0].strip().endswith('.jpg')):
                            break
                        # Append continuation of caption
                        if next_line:
                            caption += ' ' + next_line
                        i += 1
                    
                    # Use first caption (comment_number=0) for each image
                    if comment_num == '0' and img_name not in self.captions:
                        self.captions[img_name] = caption
                else:
                    i += 1
        else:
            # Fall back to individual text files (image_name.txt)
            print(f"Loading captions from text files in {self.captions_dir}")
            for img_path in self.image_paths:
                img_name = os.path.basename(img_path)
                caption_file = os.path.join(self.captions_dir, 
                                           img_name.replace('.jpg', '.txt').replace('.jpeg', '.txt'))
                if os.path.exists(caption_file):
                    with open(caption_file, 'r', encoding='utf-8') as f:
                        self.captions[img_name] = f.read().strip()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img_filename = os.path.basename(img_path)
        caption = self.captions.get(img_filename, "A photo")

        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            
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


# Keep old class for backward compatibility
class ImageNetCaptionDataset(Dataset):
    """
    DEPRECATED: Use FlickrCaptionDataset instead.
    
    Dataset to load ImageNet-256 images and their corresponding
    pre-computed text captions.
    """
    def __init__(self, 
                 root_dir: str, 
                 captions_file: str, 
                 transform=None, 
                 captioner=None):
        self.root_dir = root_dir
        self.transform = transform
        self.captioner = captioner
        
        # Find all images
        self.image_paths = glob(os.path.join(root_dir, "**/*.JPEG"), recursive=True)
        self.image_paths.extend(glob(os.path.join(root_dir, "**/*.jpg"), recursive=True))
        self.image_paths.extend(glob(os.path.join(root_dir, "**/*.png"), recursive=True))
        
        # Load captions
        if not os.path.exists(captions_file):
            print(f"Warning: Captions file not found at {captions_file}.")
            self.captions = {}
        else:
            with open(captions_file, 'r') as f:
                self.captions = json.load(f)

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_filename = list(self.captions.keys())[idx]
        caption = self.captions[img_filename]
        
        img_path = next((p for p in self.image_paths if os.path.basename(p) == img_filename), None)
        
        if not img_path:
            return self.__getitem__((idx + 1) % len(self))

        try:
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return {
                "image": image,
                "caption": caption,
                "filename": img_filename
            }
        
        except Exception as e:
            print(f"Error loading data at index {idx} (path: {img_path}): {e}")
            return self.__getitem__((idx + 1) % len(self))
