import torch
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import numpy as np
import lpips
from torch_fidelity import calculate_metrics
import torchvision
import os
import tempfile
import shutil

@torch.no_grad()
def calculate_reconstruction_metrics(
    dataloader, 
    t5_encoder, 
    tokenizer, 
    detokenizer, 
    config,
    device="cuda"
):
    """
    Calculates all reconstruction metrics (rFID, PSNR, SSIM, LPIPS).
    """
    psnr_scores, ssim_scores, lpips_scores = [], [], []
    lpips_model = lpips.LPIPS(net='vgg').to(device)
    
    true_images_list = []
    rec_images_list = []

    limit_batches = config['evaluation'].get('limit_batches', -1)
    
    pbar = tqdm(dataloader, desc="Calculating Metrics")
    for i, batch in enumerate(pbar):
        if limit_batches > 0 and i >= limit_batches:
            break
            
        image_true = batch['image'].to(device)
        captions = batch['caption']
        
        # Get reconstructions
        text_tokens, text_mask = t5_encoder(captions)
        image_tokens = tokenizer(image_true, text_tokens, text_mask)
        image_rec = detokenizer(image_tokens, text_tokens, text_mask)
        
        # fidelity metrics require saving images, so we'll collect them
        true_images_list.append(image_true.cpu())
        rec_images_list.append(image_rec.cpu())

        # Unnormalize for PSNR/SSIM (range [0, 1])
        image_true_np = (image_true * 0.5 + 0.5).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
        image_rec_np = (image_rec * 0.5 + 0.5).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
        
        # LPIPS (requires range [-1, 1])
        lpips_val = lpips_model(image_true, image_rec).mean().item()
        lpips_scores.append(lpips_val)
        
        for j in range(image_true_np.shape[0]):
            psnr_scores.append(psnr(
                image_true_np[j], 
                image_rec_np[j], 
                data_range=1.0
            ))
            ssim_scores.append(ssim(
                image_true_np[j], 
                image_rec_np[j], 
                data_range=1.0, 
                multichannel=True,
                channel_axis=-1
            ))
            
    # --- Calculate rFID ---
    # torch-fidelity requires saving images to temp directories
    print("Calculating rFID... (This may take a while)")
    all_true_images = torch.cat(true_images_list, dim=0)
    all_rec_images = torch.cat(rec_images_list, dim=0)
    
    # Create temporary directories for FID calculation
    temp_dir = tempfile.mkdtemp()
    true_dir = os.path.join(temp_dir, 'true')
    rec_dir = os.path.join(temp_dir, 'rec')
    os.makedirs(true_dir, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    
    # Save images to temp directories
    for i in range(min(len(all_true_images), 1000)):  # Limit to 1000 for speed
        true_img = (all_true_images[i] * 0.5 + 0.5).clamp(0, 1)
        rec_img = (all_rec_images[i] * 0.5 + 0.5).clamp(0, 1)
        torchvision.utils.save_image(true_img, os.path.join(true_dir, f'{i:05d}.png'))
        torchvision.utils.save_image(rec_img, os.path.join(rec_dir, f'{i:05d}.png'))
    
    try:
        metrics = calculate_metrics(
            input1=true_dir,
            input2=rec_dir,
            cuda=True,
            isc=False,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
        )
        rfid = metrics['frechet_inception_distance']
    finally:
        # Clean up temp directories
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    # --- Compile final results ---
    results = {
        'rFID': rfid,
        'PSNR': np.mean(psnr_scores),
        'SSIM': np.mean(ssim_scores),
        'LPIPS': np.mean(lpips_scores)
    }
    
    return results

def calculate_generation_metrics():
    """Stub for Phase 2 generation metrics (FID, CLIP Score)."""
    print("Generation metrics (FID, CLIP Score) are for Phase 2 (generator).")
    return {"gFID": -1, "CLIPScore": -1}

def save_reconstructed_images(dataloader, text_encoder, tokenizer, detokenizer, device, output_dir, num_images):
    """Runs inference and saves a grid of original vs. reconstructed images."""
    import os

    images_saved = 0
    pbar = tqdm(dataloader, desc="Generating Images")
    for i, batch in enumerate(pbar):
        if images_saved >= num_images:
            break

        images = batch['image'].to(device)
        captions = batch['caption']
        
        with torch.no_grad():
            text_embeds, text_mask = text_encoder(captions)
            tokens = tokenizer(images, text_tokens=text_embeds, text_mask=text_mask)
            recon_images = detokenizer(tokens, text_tokens=text_embeds, text_mask=text_mask)

        # Save each image pair in the batch
        for j in range(images.size(0)):
            if images_saved < num_images:
                original_img = images[j]
                recon_img = recon_images[j]
                
                # Create a side-by-side image
                grid = torchvision.utils.make_grid([original_img, recon_img], nrow=2, padding=2, normalize=True)
                
                save_path = os.path.join(output_dir, f"recon_{images_saved:04d}.png")
                torchvision.utils.save_image(grid, save_path)
                images_saved += 1

def save_reconstruction_grid(originals, reconstructions, output_path):
    """
    Saves a grid of original and reconstructed images.
    """
    # Create a grid of images
    grid = torch.cat([originals, reconstructions], dim=0)
    grid = torchvision.utils.make_grid(grid, nrow=originals.size(0), normalize=True, scale_each=True)
    
    # Save the grid
    torchvision.utils.save_image(grid, output_path)