"""
Compare multiple model checkpoints and generate metrics comparison table.
Usage: python scripts/compare_models.py
"""
import os
import sys
import torch
import json
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import load_config, deep_update
from src.data.dataset import FlickrCaptionDataset
from src.data.transforms import get_eval_transforms
from src.train.train_tokenizer import setup_models
from src.eval.metrics import calculate_reconstruction_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Define model variants to compare
MODEL_CONFIGS = [
    {
        "name": "16 tokens",
        "checkpoint": "outputs/checkpoints/flickr_4k_16tok/latest.pth",
        "num_tokens": 16
    },
    {
        "name": "32 tokens",
        "checkpoint": "outputs/checkpoints/flickr_4k_32tok/latest.pth",
        "num_tokens": 32
    },
    {
        "name": "64 tokens (baseline)",
        "checkpoint": "outputs/checkpoints/flickr_4k/latest.pth",
        "num_tokens": 64
    },
    {
        "name": "128 tokens",
        "checkpoint": "outputs/checkpoints/flickr_4k_128tok/latest.pth",
        "num_tokens": 128
    },
]

def evaluate_checkpoint(checkpoint_path, eval_config):
    """Evaluate a single checkpoint and return metrics."""
    if not os.path.exists(checkpoint_path):
        print(f"  ⚠️  Checkpoint not found: {checkpoint_path}")
        return None
    
    print(f"  Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    train_config = checkpoint.get('config', {})
    config = deep_update(train_config, eval_config)
    
    # Setup models
    models = setup_models(config)
    
    # Load weights
    if 'models' in checkpoint:
        models.tokenizer.load_state_dict(checkpoint['models']['tokenizer'])
        models.detokenizer.load_state_dict(checkpoint['models']['detokenizer'])
    else:
        models.tokenizer.load_state_dict(checkpoint.get('tokenizer_state_dict', {}))
        models.detokenizer.load_state_dict(checkpoint.get('detokenizer_state_dict', {}))
    
    models.tokenizer.eval()
    models.detokenizer.eval()
    models.t5_encoder.eval()
    
    # Setup dataset
    eval_transforms = get_eval_transforms(config['data']['image_size'])
    dataset = FlickrCaptionDataset(
        images_dir=config['dataset']['images_dir'],
        captions_dir=config['dataset']['captions_dir'],
        transform=eval_transforms,
        max_samples=config['evaluation'].get('max_samples', None)
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # Calculate metrics
    print(f"  Calculating metrics...")
    results = calculate_reconstruction_metrics(
        dataloader,
        models.t5_encoder,
        models.tokenizer,
        models.detokenizer,
        config,
        device=DEVICE
    )
    
    # Add training info
    results['epoch'] = checkpoint.get('epoch', 'N/A')
    results['steps'] = checkpoint.get('global_step', 'N/A')
    
    return results

def main():
    print("\n" + "="*80)
    print("MODEL COMPARISON - Token Count Ablation Study")
    print("="*80 + "\n")
    
    # Load evaluation config
    eval_config = load_config('configs/flickr_eval.yaml')
    
    all_results = []
    
    for model_cfg in MODEL_CONFIGS:
        print(f"\n📊 Evaluating: {model_cfg['name']}")
        print("-" * 80)
        
        results = evaluate_checkpoint(model_cfg['checkpoint'], eval_config)
        
        if results:
            results['name'] = model_cfg['name']
            results['num_tokens'] = model_cfg['num_tokens']
            all_results.append(results)
            print(f"  ✅ Results: PSNR={results['PSNR']:.2f}, SSIM={results['SSIM']:.4f}, "
                  f"LPIPS={results['LPIPS']:.4f}, FID={results['rFID']:.2f}")
        else:
            print(f"  ❌ Skipped (checkpoint not found)")
    
    # Print comparison table
    print("\n\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80 + "\n")
    
    if not all_results:
        print("No results to display. Train the models first.")
        return
    
    # Header
    print(f"{'Model':<25} {'Tokens':<10} {'PSNR↑':<10} {'SSIM↑':<10} {'LPIPS↓':<10} {'FID↓':<10} {'Epoch':<8}")
    print("-" * 80)
    
    # Sort by number of tokens
    all_results.sort(key=lambda x: x['num_tokens'])
    
    for res in all_results:
        print(f"{res['name']:<25} {res['num_tokens']:<10} "
              f"{res['PSNR']:<10.2f} {res['SSIM']:<10.4f} "
              f"{res['LPIPS']:<10.4f} {res['rFID']:<10.2f} {res['epoch']:<8}")
    
    # Save to JSON
    output_file = 'outputs/model_comparison.json'
    os.makedirs('outputs', exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ Results saved to: {output_file}\n")
    
    # Print interpretation
    print("\n" + "="*80)
    print("METRIC INTERPRETATION")
    print("="*80)
    print("PSNR (Peak Signal-to-Noise Ratio): Higher is better (>20 dB is good)")
    print("SSIM (Structural Similarity): Higher is better (0-1 scale, >0.7 is good)")
    print("LPIPS (Learned Perceptual Loss): Lower is better (perceptual distance)")
    print("FID (Frechet Inception Distance): Lower is better (distribution similarity)")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
