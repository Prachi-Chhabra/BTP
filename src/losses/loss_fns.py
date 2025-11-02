import torch
import torch.nn as nn
import lpips
from ..models.discriminator import StyleGANDiscriminator

class PerceptualLoss(nn.Module):
    """
    LPIPS Perceptual Loss.
    """
    def __init__(self, net='vgg', device='cuda'):
        super().__init__()
        self.model = lpips.LPIPS(net=net).to(device)
        
    def forward(self, x, y):
        return self.model(x, y).mean()

class CombinedLoss(nn.Module):
    """
    Combines reconstruction, perceptual (LPIPS), and optional GAN losses.

    Expects a config dict shaped like:
      losses:
        reconstruction: { type: "l1"|"mse", weight: float }
        perceptual: { weight: float, model: "alex"|"vgg" }
        gan: { weight: float, discriminator: { ... } }
    """
    def __init__(self, config: dict, device: str = 'cuda'):
        super().__init__()
        self.config = config or {}
        self.device = device

        # 1) Reconstruction loss (L1 or MSE)
        recon_cfg = self.config.get('reconstruction', {})
        self.recon_weight = float(recon_cfg.get('weight', 0.0) or 0.0)
        if self.recon_weight > 0:
            recon_type = (recon_cfg.get('type', 'l1') or 'l1').lower()
            if recon_type == 'mse' or recon_type == 'l2':
                self.recon_loss = nn.MSELoss()
            else:
                self.recon_loss = nn.L1Loss()

        # 2) Perceptual (LPIPS)
        perc_cfg = self.config.get('perceptual', {})
        self.perc_weight = float(perc_cfg.get('weight', 0.0) or 0.0)
        if self.perc_weight > 0:
            lpips_model = perc_cfg.get('model', 'alex') or 'alex'
            self.perceptual_loss = PerceptualLoss(net=lpips_model, device=device)

        # 3) GAN loss (PatchGAN discriminator + BCEWithLogits)
        gan_cfg = self.config.get('gan', {})
        self.gan_weight = float(gan_cfg.get('weight', 0.0) or 0.0)
        if self.gan_weight > 0:
            self.discriminator = StyleGANDiscriminator().to(device)
            self.gan_loss = nn.BCEWithLogitsLoss()

    def get_discriminator(self):
        """Returns the discriminator for optimizer setup."""
        if hasattr(self, 'discriminator'):
            return self.discriminator
        return None

    def forward(self, rec_image, true_image, is_generator_pass: bool = True):
        """
        Calculates the combined loss for the autoencoder (generator).
        
        Args:
            rec_image: Reconstructed image
            true_image: Original image
            is_generator_pass: True if training the generator (autoencoder),
                               False if training the discriminator.
        """
        loss_dict = {}
        total_loss = None  # accumulate differentiable loss tensors
        
        # --- Generator (Autoencoder) Losses ---
        if is_generator_pass:
            # Reconstruction
            if hasattr(self, 'recon_loss') and self.recon_weight > 0:
                rec_val = self.recon_loss(rec_image, true_image)
                loss_dict['loss_recon'] = rec_val.item()
                total_loss = (rec_val * self.recon_weight) if total_loss is None else (total_loss + rec_val * self.recon_weight)
                
            # Perceptual Loss
            if hasattr(self, 'perceptual_loss') and self.perc_weight > 0:
                p_val = self.perceptual_loss(rec_image, true_image)
                loss_dict['loss_perceptual'] = p_val.item()
                total_loss = p_val * self.perc_weight if total_loss is None else (total_loss + p_val * self.perc_weight)
                
            # GAN Generator Loss 
            if hasattr(self, 'gan_loss') and self.gan_weight > 0:
                d_fake_logits = self.discriminator(rec_image)
                g_val = self.gan_loss(d_fake_logits, torch.ones_like(d_fake_logits).to(self.device))
                loss_dict['loss_gan_g'] = g_val.item()
                total_loss = g_val * self.gan_weight if total_loss is None else (total_loss + g_val * self.gan_weight)

            # LeCAM Loss intentionally omitted (not configured)
        
        # --- Discriminator Losses ---
        else:
            if hasattr(self, 'gan_loss') and self.gan_weight > 0:
                # Real images
                d_real = self.discriminator(true_image)
                loss_d_real = self.gan_loss(d_real, torch.ones_like(d_real).to(self.device))
                
                # Fake images
                d_fake = self.discriminator(rec_image.detach())
                loss_d_fake = self.gan_loss(d_fake, torch.zeros_like(d_fake).to(self.device))
                
                total_loss = (loss_d_real + loss_d_fake) * 0.5
                loss_dict['loss_d_real'] = loss_d_real.item()
                loss_dict['loss_d_fake'] = loss_d_fake.item()
                loss_dict['loss_d'] = total_loss.item()
            else:
                # If no GAN configured, return a zero tensor on correct device (won't be used as optimizer_d won't exist)
                total_loss = torch.zeros((), device=self.device, requires_grad=True)
        # Safety fallback: if no component created a loss (shouldn't happen with our config),
        # use simple MSE to ensure a valid gradient signal.
        if total_loss is None:
            fallback = nn.MSELoss()(rec_image, true_image)
            loss_dict['loss_fallback_mse'] = fallback.item()
            total_loss = fallback

        return total_loss, loss_dict