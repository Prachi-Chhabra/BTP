import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

from ..utils.config import get_config_from_args
from ..utils.logging import Logger
from ..data.dataset import ImageNetCaptionDataset, FlickrCaptionDataset
from ..data.transforms import get_train_transforms
from ..text.t5_encoder import FrozenT5Encoder
from ..models.tokenizer import TexTokTokenizer
from ..models.detokenizer import TexTokDetokenizer
from ..losses.loss_fns import CombinedLoss

# Set device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def setup_models(config: dict):
    """Initialize all models required for training."""
    
    # 1. Frozen T5 Text Encoder
    t5_encoder = FrozenT5Encoder(
        model_name=config['model']['text_encoder_name'],
        device=DEVICE
    )
    
    # 2. TexTok Tokenizer
    tokenizer = TexTokTokenizer(
        vit_model_name=config['model']['vit_model_name'],
        image_size=config['data']['image_size'],
        text_hidden_dim=t5_encoder.model.config.hidden_size,
        num_image_tokens=config['model']['tokenizer']['num_image_tokens'],
        output_dim=config['model']['tokenizer']['output_dim']
    ).to(DEVICE)
    
    # 3. TexTok Detokenizer
    detokenizer = TexTokDetokenizer(
        vit_model_name=config['model']['vit_model_name'],
        image_size=config['data']['image_size'],
        patch_size=config['data']['patch_size'],
        text_hidden_dim=t5_encoder.model.config.hidden_size,
        num_image_tokens=config['model']['tokenizer']['num_image_tokens'],
        image_token_dim=config['model']['tokenizer']['output_dim']
    ).to(DEVICE)
    
    return nn.ModuleDict({
        't5_encoder': t5_encoder,
        'tokenizer': tokenizer,
        'detokenizer': detokenizer
    })

def setup_data(config: dict) -> DataLoader:
    """Initialize dataset and dataloader."""
    # Get image size from either 'data' or 'dataset' config section
    if 'dataset' in config and 'image_size' in config['dataset']:
        image_size = config['dataset']['image_size']
    else:
        image_size = config['data']['image_size']
    
    transforms = get_train_transforms(image_size)
    
    # Check if using Flickr or ImageNet dataset
    dataset_name = config.get('dataset', {}).get('name', 'imagenet')
    
    if dataset_name == 'flickr':
        # Use Flickr dataset
        dataset = FlickrCaptionDataset(
            images_dir=config['dataset']['images_dir'],
            captions_dir=config['dataset']['captions_dir'],
            transform=transforms,
            max_samples=config['dataset'].get('max_samples', None)
        )
    else:
        # Use ImageNet dataset (backward compatibility)
        dataset = ImageNetCaptionDataset(
            root_dir=config['data']['path'],
            captions_file=config['data']['captions_path'],
            transform=transforms
        )
    
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Please check the dataset paths in your config file.")
    
    # Get batch_size and num_workers from appropriate section
    batch_size = config.get('training', {}).get('batch_size', 8)
    num_workers = config.get('data', {}).get('num_workers', 
                                              config.get('training', {}).get('num_workers', 0))
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader

def setup_optimizer_and_loss(models: nn.ModuleDict, config: dict):
    """Initialize optimizer, scheduler, and loss function."""
    
    # Loss Function
    loss_fn = CombinedLoss(config['training']['losses'], device=DEVICE)
    
    # Optimizer (only for tokenizer and detokenizer)
    # T5 is frozen
    params_to_optimize = list(models['tokenizer'].parameters()) + \
                         list(models['detokenizer'].parameters())
    
    opt_name = config['training'].get('optimizer', 'Adam')
    lr = float(config['training'].get('lr', 1e-4))
    
    if opt_name == "AdamW":
        optimizer_g = optim.AdamW(params_to_optimize, lr=lr)
    else:
        optimizer_g = optim.Adam(params_to_optimize, lr=lr)
    
    # Optional GAN discriminator optimizer
    optimizer_d = None
    discriminator = loss_fn.get_discriminator()
    if discriminator:
        optimizer_d = optim.AdamW(discriminator.parameters(), lr=lr)

    # Scheduler (optional)
    scheduler_g = None
    sched_cfg = config['training'].get('scheduler')
    if isinstance(sched_cfg, dict) and (sched_cfg.get('name') == 'CosineAnnealing'):
        T_max = int(sched_cfg.get('T_max', config['training'].get('epochs', 100)))
        eta_min = float(sched_cfg.get('eta_min', 1e-6))
        scheduler_g = optim.lr_scheduler.CosineAnnealingLR(optimizer_g, T_max=T_max, eta_min=eta_min)
    
    return loss_fn, optimizer_g, optimizer_d, scheduler_g

def save_checkpoint(epoch, models, optimizer, config):
    """Saves a model checkpoint."""
    save_dir = config['checkpoints']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    state = {
        'epoch': epoch,
        'tokenizer_state_dict': models.tokenizer.state_dict(),
        'detokenizer_state_dict': models.detokenizer.state_dict(),
        'optimizer_g_state_dict': optimizer.state_dict(),
        'config': config
    }
    
    torch.save(state, f"{save_dir}/textok_epoch_{epoch}.pth")
    print(f"Checkpoint saved to {save_dir}/textok_epoch_{epoch}.pth")


def main():
    """Main training script."""
    config = get_config_from_args()
    
    # 1. Setup
    logger = Logger(config)
    models = setup_models(config)
    dataloader = setup_data(config)
    loss_fn, optimizer_g, optimizer_d, scheduler_g = setup_optimizer_and_loss(models, config)
    
    # Watch models with logger (W&B)
    logger.watch([models['tokenizer'], models['detokenizer']])
    
    global_step = 0
    use_amp = (DEVICE == 'cuda') and bool(config.get('training', {}).get('amp', True))
    grad_accum_steps = int(config.get('training', {}).get('grad_accum_steps', 1))
    scaler = GradScaler(enabled=use_amp)
    
    print("Starting training...")
    for epoch in range(config['training']['epochs']):
        models['tokenizer'].train()
        models['detokenizer'].train()
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}")
        
        for batch in pbar:
            image = batch['image'].to(DEVICE)
            captions = batch['caption']
            
            # --- Autoencoder (Generator) Pass ---
            if global_step % grad_accum_steps == 0:
                optimizer_g.zero_grad()
            
            # 1. Get text tokens (frozen T5)
            #
            with torch.no_grad():
                text_tokens, text_mask = models['t5_encoder'](captions)
            
            # 2. Tokenize (Image -> Z)
            #
            with autocast(enabled=use_amp):
                image_tokens = models['tokenizer'](image, text_tokens, text_mask)
                # 3. Detokenize (Z -> Image)
                rec_image = models['detokenizer'](image_tokens, text_tokens, text_mask)
                # 4. Calculate Generator Loss
                g_loss, g_loss_dict = loss_fn(rec_image, image, is_generator_pass=True)
                g_loss_scaled = g_loss / grad_accum_steps

            if use_amp:
                scaler.scale(g_loss_scaled).backward()
            else:
                g_loss_scaled.backward()

            # Step every grad_accum_steps
            if (global_step + 1) % grad_accum_steps == 0:
                if use_amp:
                    scaler.step(optimizer_g)
                    scaler.update()
                else:
                    optimizer_g.step()
            
            # --- Discriminator Pass (Optional) ---
            if optimizer_d:
                optimizer_d.zero_grad()
                with autocast(enabled=use_amp):
                    d_loss, d_loss_dict = loss_fn(rec_image, image, is_generator_pass=False)
                    d_loss_scaled = d_loss / grad_accum_steps
                if use_amp:
                    scaler.scale(d_loss_scaled).backward()
                else:
                    d_loss_scaled.backward()
                if (global_step + 1) % grad_accum_steps == 0:
                    if use_amp:
                        scaler.step(optimizer_d)
                    else:
                        optimizer_d.step()
                g_loss_dict.update(d_loss_dict) # Combine dicts for logging
            
            # --- Logging ---
            log_interval = int(config.get('logging', {}).get('log_interval', config.get('logging', {}).get('log_every', 100)))
            if global_step % log_interval == 0:
                logger.log_metrics(g_loss_dict, step=global_step)
                pbar.set_postfix(g_loss_dict)
            
            log_images_interval = int(config.get('logging', {}).get('log_images_interval', config.get('logging', {}).get('save_images_every', 500)))
            if log_images_interval > 0 and global_step % log_images_interval == 0:
                logger.log_images(
                    tag="Reconstruction (True vs. Rec)",
                    images=[image[:8], rec_image[:8]],
                    step=global_step
                )
            
            global_step += 1
            
        if scheduler_g:
            scheduler_g.step()
        
        # --- Save Checkpoint ---
        if (epoch + 1) % config['checkpoints']['save_interval_epochs'] == 0:
            save_checkpoint(epoch + 1, models, optimizer_g, config)
            
    logger.close()
    print("Training complete.")

if __name__ == "__main__":
    main()