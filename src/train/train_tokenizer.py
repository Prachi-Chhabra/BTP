import os
import glob
from typing import Optional, Any
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import torchvision.utils as vutils  # For saving image files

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
        # --- FIX: T_max now read from config, but defaults to epochs ---
        T_max = int(sched_cfg.get('T_max', config['training'].get('epochs', 100)))
        # -----------------------------------------------------------------
        eta_min = float(sched_cfg.get('eta_min', 1e-6))
        scheduler_g = optim.lr_scheduler.CosineAnnealingLR(optimizer_g, T_max=T_max, eta_min=eta_min)
    
    return loss_fn, optimizer_g, optimizer_d, scheduler_g

def save_checkpoint(epoch: int,
                    global_step: int,
                    models: nn.ModuleDict,
                    optimizer_g: torch.optim.Optimizer,
                    config: dict,
                    optimizer_d: Optional[torch.optim.Optimizer] = None,
                    scheduler_g: Optional[Any] = None,
                    scaler: Optional[GradScaler] = None,
                    loss_fn: Optional[nn.Module] = None):
    """Save full training checkpoint to disk."""
    ckpt_cfg = config.get('checkpoints', {})
    save_dir = ckpt_cfg.get('save_dir', os.path.join('outputs', 'checkpoints', 'default'))
    os.makedirs(save_dir, exist_ok=True)

    # Discriminator state (if present inside loss_fn)
    d_state = None
    if loss_fn is not None:
        get_disc = getattr(loss_fn, 'get_discriminator', None)
        if callable(get_disc):
            disc = get_disc()
            if disc is not None:
                d_state = disc.state_dict()  # type: ignore[attr-defined]

    state = {
        'epoch': epoch,
        'global_step': global_step,
        'models': {
            'tokenizer': models['tokenizer'].state_dict(),
            'detokenizer': models['detokenizer'].state_dict(),
        },
        'optimizer_g': optimizer_g.state_dict(),
        'optimizer_d': optimizer_d.state_dict() if optimizer_d is not None else None,
    'scheduler_g': scheduler_g.state_dict() if (scheduler_g is not None and hasattr(scheduler_g, 'state_dict')) else None,
        'scaler': scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None,
        'discriminator': d_state,
        'config': config,
    }

    filename = os.path.join(save_dir, f"textok_step{global_step}_epoch{epoch}.pth")
    torch.save(state, filename)
    # Also save/update a 'latest' pointer for easy resume
    latest = os.path.join(save_dir, 'latest.pth')
    try:
        torch.save(state, latest)
    except Exception:
        pass
    print(f"Checkpoint saved: {filename}")
    
    # Keep only the last 3 checkpoints to save disk space
    max_checkpoints = ckpt_cfg.get('max_keep', 3)
    if max_checkpoints > 0:
        pattern = os.path.join(save_dir, 'textok_step*.pth')
        ckpt_files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
        # Remove old checkpoints (keep the newest max_checkpoints)
        for old_ckpt in ckpt_files[max_checkpoints:]:
            try:
                os.remove(old_ckpt)
                print(f"Removed old checkpoint: {old_ckpt}")
            except Exception as e:
                print(f"Failed to remove {old_ckpt}: {e}")


def _find_latest_checkpoint(save_dir: str) -> Optional[str]:
    pattern = os.path.join(save_dir, '*.pth')
    files = glob.glob(pattern)
    if not files:
        return None
    # Sort by modified time (newest first)
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0]


def load_checkpoint(ckpt_path: str,
                    models: nn.ModuleDict,
                    optimizer_g: torch.optim.Optimizer,
                    optimizer_d: Optional[torch.optim.Optimizer] = None,
                    scheduler_g: Optional[Any] = None,
                    scaler: Optional[GradScaler] = None,
                    loss_fn: Optional[nn.Module] = None):
    """Load training state from a checkpoint file.

    Returns: (start_epoch, global_step)
    """
    if ckpt_path is None or not os.path.isfile(ckpt_path):
        return 0, 0

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    # Models
    models['tokenizer'].load_state_dict(checkpoint['models']['tokenizer'])
    models['detokenizer'].load_state_dict(checkpoint['models']['detokenizer'])

    # Optimizers / Scheduler / Scaler
    if 'optimizer_g' in checkpoint and checkpoint['optimizer_g'] is not None:
        optimizer_g.load_state_dict(checkpoint['optimizer_g'])
    if optimizer_d is not None and checkpoint.get('optimizer_d') is not None:
        optimizer_d.load_state_dict(checkpoint['optimizer_d'])
    if scheduler_g is not None and checkpoint.get('scheduler_g') is not None and hasattr(scheduler_g, 'load_state_dict'):
        try:
            scheduler_g.load_state_dict(checkpoint['scheduler_g'])
        except Exception:
            pass
    if scaler is not None and checkpoint.get('scaler') is not None and scaler.is_enabled():
        try:
            scaler.load_state_dict(checkpoint['scaler'])
        except Exception:
            pass

    # Discriminator (inside loss_fn)
    if loss_fn is not None:
        get_disc = getattr(loss_fn, 'get_discriminator', None)
        if callable(get_disc):
            discriminator = get_disc()
            if discriminator is not None and checkpoint.get('discriminator') is not None:
                discriminator.load_state_dict(checkpoint['discriminator'])  # type: ignore[attr-defined]

    start_epoch = int(checkpoint.get('epoch', 0))
    global_step = int(checkpoint.get('global_step', 0))
    print(f"Loaded checkpoint from {ckpt_path} (epoch={start_epoch}, step={global_step})")
    return start_epoch, global_step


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
    
    # Checkpoint settings
    ckpt_cfg = config.get('checkpoints', {})
    save_dir = ckpt_cfg.get('save_dir', os.path.join('outputs', 'checkpoints', 'default'))
    save_every_steps = int(ckpt_cfg.get('save_interval_steps', 1000))
    save_every_epochs = int(ckpt_cfg.get('save_interval_epochs', 1))
    resume = bool(ckpt_cfg.get('resume', True))
    resume_path = ckpt_cfg.get('resume_path', None)

    global_step = 0
    use_amp = (DEVICE == 'cuda') and bool(config.get('training', {}).get('amp', True))
    grad_accum_steps = int(config.get('training', {}).get('grad_accum_steps', 1))
    scaler = GradScaler(enabled=use_amp)
    
    # Optionally resume
    start_epoch = 0
    if resume:
        auto_path = resume_path or _find_latest_checkpoint(save_dir)
        if auto_path:
            start_epoch, global_step = load_checkpoint(auto_path, models, optimizer_g, optimizer_d, scheduler_g, scaler, loss_fn)

    print("Starting training...")
    
    # --- ADDED: For epoch-level loss logging ---
    loss_accumulator_g = 0.0
    loss_accumulator_d = 0.0
    steps_in_epoch = 0
    # ------------------------------------------

    for epoch in range(start_epoch, config['training']['epochs']):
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
            
            # --- ADDED: Accumulate G-loss ---
            loss_accumulator_g += g_loss.item()
            # ----------------------------------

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
                
                # --- ADDED: Accumulate D-loss ---
                if d_loss is not None: # d_loss might be 0 if GAN weight is 0
                    loss_accumulator_d += d_loss.item()
                # ----------------------------------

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
            # Step-level loss logging
            log_interval = int(config.get('logging', {}).get('log_interval', config.get('logging', {}).get('log_every', 100)))
            if global_step % log_interval == 0:
                logger.log_metrics(g_loss_dict, step=global_step)
                pbar.set_postfix(g_loss_dict)
            
            # Image logging (to TensorBoard) and saving (to disk)
            log_images_interval = int(config.get('logging', {}).get('save_images_every', 500))
            
            if log_images_interval > 0 and global_step % log_images_interval == 0:
                
                # 1. Log to TensorBoard (for the scrollbar)
                logger.log_images(
                    tag="Reconstruction (True vs. Rec)",
                    images=[image[:8], rec_image[:8]],
                    step=global_step
                )
                
                # 2. Save images to disk
                # --- FIX: Read from 'images' config section ---
                img_cfg = config.get('images', {})
                save_dir = img_cfg.get('output_dir', None) # e.g., "outputs/images/flickr_4k"
                # ------------------------------------------------
                
                if save_dir:
                    save_path = os.path.join(save_dir, 'reconstructions')
                    os.makedirs(save_path, exist_ok=True)
                    
                    # Denormalize from [-1, 1] to [0, 1] (assumes Tanh output)
                    def denorm(x):
                        return (x.clamp(-1, 1) + 1) / 2
                        
                    with torch.no_grad():
                        num_samples = min(image.shape[0], 8) # Show 8 samples max
                        originals = image[:num_samples]
                        recons = rec_image[:num_samples]
                        
                        # Stack them: Row 1: Originals, Row 2: Reconstructions
                        grid = torch.cat([originals, recons], dim=0)
                        
                        vutils.save_image(
                            denorm(grid), 
                            os.path.join(save_path, f"reconstruction_step_{global_step:06d}.png"),
                            nrow=num_samples # This will put originals on top, recons below
                        )
            
            global_step += 1
            
            # --- ADDED: Increment step counter ---
            steps_in_epoch += 1
            # -------------------------------------

            # Periodic checkpoint save by steps
            if save_every_steps > 0 and (global_step % save_every_steps == 0):
                save_checkpoint(epoch + 1, global_step, models, optimizer_g, config,
                                optimizer_d=optimizer_d, scheduler_g=scheduler_g,
                                scaler=scaler, loss_fn=loss_fn)
            
        # --- ADDED: Log average epoch losses ---
        if steps_in_epoch > 0:
            avg_epoch_g_loss = loss_accumulator_g / steps_in_epoch
            logger.log_metrics({"epoch/avg_generator_loss": avg_epoch_g_loss}, step=epoch + 1)
            
            if optimizer_d and loss_accumulator_d > 0:
                avg_epoch_d_loss = loss_accumulator_d / steps_in_epoch
                logger.log_metrics({"epoch/avg_discriminator_loss": avg_epoch_d_loss}, step=epoch + 1)

        # Reset accumulators for next epoch
        loss_accumulator_g = 0.0
        loss_accumulator_d = 0.0
        steps_in_epoch = 0
        # ---------------------------------------

        if scheduler_g:
            scheduler_g.step()
        
        # --- Save Checkpoint by epochs ---
        if save_every_epochs > 0 and ((epoch + 1) % save_every_epochs == 0):
            save_checkpoint(epoch + 1, global_step, models, optimizer_g, config,
                            optimizer_d=optimizer_d, scheduler_g=scheduler_g,
                            scaler=scaler, loss_fn=loss_fn)
            
    logger.close()
    print("Training complete.")

if __name__ == "__main__":
    main()