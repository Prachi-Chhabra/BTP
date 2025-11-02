# scripts/test_dataset_smoke.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils.config import load_config
from src.data.transforms import get_train_transforms
from src.data.dataset import ImageNetCaptionDataset

cfg = load_config("configs/local_imagenet.yaml")
transforms = get_train_transforms(cfg['data']['image_size'])
ds = ImageNetCaptionDataset(root_dir=cfg['data']['path'], captions_file=cfg['data']['captions_path'], transform=transforms)

if len(ds) == 0:
    print("Dataset empty — check data.path and that captions file exists and is non-empty.")
else:
    print("Dataset length:", len(ds))
    item = ds[0]
    print("Sample keys:", item.keys())
    print("Filename:", item['filename'])
    print("Caption:", item['caption'][:200])
