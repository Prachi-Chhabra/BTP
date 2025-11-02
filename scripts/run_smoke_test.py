# scripts/run_smoke_test.py
import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision

# Add src to path and import all necessary components
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils.config import load_config
from src.utils.logging import Logger
from src.train.train_tokenizer import setup_models, setup_data, setup_optimizer_and_loss

# --- Configuration ---
SMOKE_TEST_STEPS = 10

def main():
    """
    Runs a few training steps to ensure the entire pipeline is working.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run smoke test for TexTok training')
    parser.add_argument('--config', type=str, default='configs/smoke_test.yaml',
                       help='Path to config file (default: configs/smoke_test.yaml)')
    args = parser.parse_args()
    
    print(f"--- Starting Smoke Test ---")
    print(f"Loading config: {args.config}")
    config = load_config(args.config)
    
    # 1. Setup Models, Data, Optimizer, and Loss
    print("1. Initializing models, data, and optimizers...")
    logger = Logger(config)
    models = setup_models(config)
    dataloader = setup_data(config)
    loss_fn, optimizer_g, optimizer_d, _ = setup_optimizer_and_loss(models, config)
    
    # Set models to training mode
    models['tokenizer'].train()
    models['detokenizer'].train()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")

    # 2. Run Training Loop for a few steps
    print(f"\n2. Running training loop for {SMOKE_TEST_STEPS} steps...")
    pbar = tqdm(dataloader, desc=f"Smoke Test", total=SMOKE_TEST_STEPS)
    
    # Storage for all batches
    all_original_batches = []
    all_reconstructed_batches = []
    
    for i, batch in enumerate(pbar):
        if i >= SMOKE_TEST_STEPS:
            break
            
        image = batch['image'].to(device)
        captions = batch['caption']
        
        # --- Generator Pass ---
        optimizer_g.zero_grad()
        
        with torch.no_grad():
            text_tokens, text_mask = models['t5_encoder'](captions)
        
        image_tokens = models['tokenizer'](image, text_tokens, text_mask)
        rec_image = models['detokenizer'](image_tokens, text_tokens, text_mask)
        
        g_loss, g_loss_dict = loss_fn(rec_image, image, is_generator_pass=True)
        
        g_loss.backward()
        optimizer_g.step()
        
        # --- Discriminator Pass (if applicable) ---
        if optimizer_d:
            optimizer_d.zero_grad()
            d_loss, d_loss_dict = loss_fn(rec_image, image, is_generator_pass=False)
            d_loss.backward()
            optimizer_d.step()
            g_loss_dict.update(d_loss_dict)
            
        pbar.set_postfix(g_loss_dict)

        # Store all batches for later visualization
        all_original_batches.append(image.cpu())
        all_reconstructed_batches.append(rec_image.cpu())
    
    # 3. Save all 40 images in 4 PNG files (10 images per file)
    print("\n3. Saving all reconstructed images in 4 PNG files...")
    os.makedirs("outputs", exist_ok=True)
    
    # Determine how many images per file
    images_per_file = 10
    num_files = (SMOKE_TEST_STEPS + images_per_file // config['training']['batch_size'] - 1) // (images_per_file // config['training']['batch_size'])
    
    for file_idx in range(4):  # Save 4 files
        start_batch = file_idx * (images_per_file // config['training']['batch_size'])
        end_batch = min(start_batch + (images_per_file // config['training']['batch_size']), len(all_original_batches))
        
        if start_batch >= len(all_original_batches):
            break
        
        # Concatenate batches for this file
        file_originals = torch.cat(all_original_batches[start_batch:end_batch], dim=0)
        file_reconstructed = torch.cat(all_reconstructed_batches[start_batch:end_batch], dim=0)
        
        # Create comparison grid (original on top, reconstructed on bottom)
        # Limit to 10 images if we have more
        file_originals = file_originals[:10]
        file_reconstructed = file_reconstructed[:10]
        
        comparison = torch.cat([file_originals, file_reconstructed], dim=0)
        
        save_path = f"outputs/reconstruction_part{file_idx + 1}.png"
        torchvision.utils.save_image(comparison, save_path, nrow=10, normalize=True)
        print(f"   Saved {len(file_originals)} image comparisons to: {save_path}")

    logger.close()
    print(f"\n--- Smoke Test Complete ---")
    print("The pipeline ran successfully without errors.")

if __name__ == "__main__":
    main()
