import os
import sys
import torch
import argparse
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import load_config, deep_update
from src.data.dataset import ImageNetCaptionDataset
from src.data.transforms import get_eval_transforms
from src.train.train_tokenizer import setup_models
from src.eval.metrics import calculate_reconstruction_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    parser = argparse.ArgumentParser(description="Evaluate TexTok Checkpoint")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the evaluation YAML config file."
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the trained .pth checkpoint file."
    )
    args = parser.parse_args()
    
    # Load eval config
    eval_config = load_config(args.config)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint_path, map_location=DEVICE)
    train_config = checkpoint['config']
    
    # Merge configs: eval config overrides train config if keys conflict
    config = deep_update(train_config, eval_config)
    
    # 1. Setup Models
    models = setup_models(config)
    models.tokenizer.load_state_dict(checkpoint['tokenizer_state_dict'])
    models.detokenizer.load_state_dict(checkpoint['detokenizer_state_dict'])
    
    models.tokenizer.eval()
    models.detokenizer.eval()
    models.t5_encoder.eval()
    
    # 2. Setup Data
    eval_transforms = get_eval_transforms(config['data']['image_size'])
    dataset = ImageNetCaptionDataset(
        root_dir=config['data']['path'], # Assumes eval on train set, change if val set
        captions_file=config['data']['captions_path'],
        transform=eval_transforms
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers']
    )
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}.")
    print(f"Evaluating on {len(dataset)} images...")
    
    # 3. Calculate Metrics
    results = calculate_reconstruction_metrics(
        dataloader,
        models.t5_encoder,
        models.tokenizer,
        models.detokenizer,
        config,
        device=DEVICE
    )
    
    print("\n--- Evaluation Results ---")
    for key, val in results.items():
        print(f"{key}: {val:.4f}")
    print("----------------------------")

if __name__ == "__main__":
    main()