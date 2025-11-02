"""
Test script to verify the Flickr dataset loads correctly
and the pipeline is ready for training.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import FlickrCaptionDataset
from src.data.transforms import get_train_transforms
import yaml

def test_flickr_dataset():
    """Test that the Flickr dataset can be loaded."""
    
    # Load config
    config_path = "configs/flickr_train.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("=" * 60)
    print("Testing Flickr Dataset Loading")
    print("=" * 60)
    
    # Check paths
    images_dir = config['dataset']['images_dir']
    captions_dir = config['dataset']['captions_dir']
    
    print(f"\nImages directory: {images_dir}")
    print(f"Captions directory: {captions_dir}")
    print(f"Images dir exists: {os.path.exists(images_dir)}")
    print(f"Captions dir exists: {os.path.exists(captions_dir)}")
    
    if not os.path.exists(images_dir):
        print(f"\n❌ ERROR: Images directory not found!")
        print(f"   Please download the Flickr dataset and update the path in {config_path}")
        print(f"   Expected path: {images_dir}")
        return
    
    # Initialize dataset
    transforms = get_train_transforms(config['dataset']['image_size'])
    
    try:
        dataset = FlickrCaptionDataset(
            images_dir=images_dir,
            captions_dir=captions_dir,
            transform=transforms,
            max_samples=config['dataset'].get('max_samples', None)
        )
        
        print(f"\n✅ Dataset loaded successfully!")
        print(f"   Total samples: {len(dataset)}")
        
        if len(dataset) == 0:
            print("\n❌ ERROR: Dataset is empty!")
            return
        
        # Test loading first sample
        print("\n" + "=" * 60)
        print("Testing sample loading...")
        print("=" * 60)
        
        sample = dataset[0]
        print(f"\n✅ Sample loaded successfully!")
        print(f"   Image shape: {sample['image'].shape}")
        print(f"   Caption: {sample['caption'][:100]}...")  # First 100 chars
        print(f"   Filename: {sample['filename']}")
        
        # Test loading a few more samples
        print(f"\nTesting 5 random samples...")
        for i in [1, 10, 50, 100, len(dataset)-1]:
            if i < len(dataset):
                sample = dataset[i]
                print(f"  Sample {i}: {sample['filename']} - Caption length: {len(sample['caption'])} chars")
        
        print("\n" + "=" * 60)
        print("✅ All tests passed! Dataset is ready for training.")
        print("=" * 60)
        print(f"\nTo start training, run:")
        print(f"  python scripts/run_smoke_test.py --config configs/flickr_train.yaml")
        print(f"\nOr for full training:")
        print(f"  python -m src.train.train_tokenizer --config configs/flickr_train.yaml")
        
    except Exception as e:
        print(f"\n❌ ERROR loading dataset: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_flickr_dataset()
