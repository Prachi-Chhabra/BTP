import os
import sys
import torch
import argparse
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import load_config, deep_update
from src.data.dataset import FlickrCaptionDataset
from src.data.transforms import get_eval_transforms
from src.train.train_tokenizer import setup_models
from src.eval.metrics import calculate_reconstruction_metrics, save_reconstructed_images, save_reconstruction_grid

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
    parser.add_argument(
        "--grid_view",
        action="store_true",
        help="Save a grid of original vs. reconstructed images."
    )
    parser.add_argument(
        "--save_reconstructions",
        action="store_true",
        help="Save individual reconstructed images to an output folder."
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
    
    # Handle nested model state dicts
    if 'models' in checkpoint:
        models.tokenizer.load_state_dict(checkpoint['models']['tokenizer'])
        models.detokenizer.load_state_dict(checkpoint['models']['detokenizer'])
    else:
        models.tokenizer.load_state_dict(checkpoint['tokenizer_state_dict'])
        models.detokenizer.load_state_dict(checkpoint['detokenizer_state_dict'])
    
    models.tokenizer.eval()
    models.detokenizer.eval()
    models.t5_encoder.eval()
    
    # 2. Setup Data
    eval_transforms = get_eval_transforms(config['data']['image_size'])
    
    # Use Flickr dataset for evaluation
    dataset = FlickrCaptionDataset(
        images_dir=config['dataset']['images_dir'],
        captions_dir=config['dataset']['captions_dir'],
        transform=eval_transforms,
        max_samples=config['evaluation'].get('max_samples', None) # Allow limiting samples for eval
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False,
        num_workers=config.get('data', {}).get('num_workers', 0)
    )
    
    # 3. Calculate Metrics or Save Reconstructions
    if args.grid_view:
        output_dir = config['evaluation'].get('output_dir', 'outputs/eval')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "reconstruction_grid.png")
        
        print(f"Saving reconstruction grid to {output_path}...")
        
        # Get a single batch for the grid
        batch = next(iter(dataloader))
        image_true = batch['image'].to(DEVICE)
        captions = batch['caption']
        
        # Get reconstructions
        text_tokens, text_mask = models.t5_encoder(captions)
        image_tokens = models.tokenizer(image_true, text_tokens, text_mask)
        image_rec = models.detokenizer(image_tokens, text_tokens, text_mask)
        
        save_reconstruction_grid(image_true, image_rec, output_path)
        print(f"Saved grid. You can view it at: {output_path}")
        
    elif args.save_reconstructions:
        output_dir = config['evaluation'].get('output_dir', 'outputs/eval/reconstructions')
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving reconstructed images to {output_dir}...")
        save_reconstructed_images(
            dataloader,
            models.t5_encoder,
            models.tokenizer,
            models.detokenizer,
            device=DEVICE,
            output_dir=output_dir,
            num_images=config['evaluation'].get('num_images_to_save', 16)
        )
        print(f"Saved images. You can view them in the folder: {output_dir}")
    else:
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}.")
        print(f"Evaluating on {len(dataset)} images...")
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