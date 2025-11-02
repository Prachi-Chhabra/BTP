import torch
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import numpy as np
import lpips
from torch_fidelity import calculate_metrics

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
    # This requires saving images to disk or passing tensor lists
    print("Calculating rFID... (This may take a while)")
    all_true_images = torch.cat(true_images_list, dim=0)
    all_rec_images = torch.cat(rec_images_list, dim=0)
    
    # torch-fidelity expects [0, 255] uint8
    all_true_images_uint8 = (all_true_images * 0.5 + 0.5).clamp(0, 1) * 255
    all_rec_images_uint8 = (all_rec_images * 0.5 + 0.5).clamp(0, 1) * 255
    
    metrics = calculate_metrics(
        input1_name="true",
        input1_features_list=all_true_images_uint8,
        input2_name="rec",
        input2_features_list=all_rec_images_uint8,
        cuda=True,
        isc=False,
        fid=True,
        kid=False,
        prc=False,
        verbose=False,
    )
    
    rfid = metrics['frechet_inception_distance']
    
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