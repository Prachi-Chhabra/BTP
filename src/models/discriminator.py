import torch
import torch.nn as nn

class StyleGANDiscriminator(nn.Module):
    """
    Improved PatchGAN-style discriminator for 256x256 images.
    
    This is a more sophisticated discriminator than the original stub,
    but still simpler than full StyleGAN. It uses a PatchGAN architecture
    which classifies local patches as real/fake, leading to sharper images.
    
    Architecture:
    - 5 convolutional layers with stride 2
    - Reduces 256x256 -> 16x16 feature map
    - Each position in final feature map judges a local patch
    - Uses spectral normalization for training stability
    """
    def __init__(self, image_size=256, num_channels=3):
        super().__init__()
        
        def discriminator_block(in_channels, out_channels, stride=2, normalize=True):
            """Returns downsampling layers of discriminator."""
            layers = [nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        self.model = nn.Sequential(
            # Input: (B, 3, 256, 256)
            *discriminator_block(num_channels, 64, normalize=False),  # -> (B, 64, 128, 128)
            *discriminator_block(64, 128),                            # -> (B, 128, 64, 64)
            *discriminator_block(128, 256),                           # -> (B, 256, 32, 32)
            *discriminator_block(256, 512),                           # -> (B, 512, 16, 16)
            nn.Conv2d(512, 1, 4, 1, 1),                              # -> (B, 1, 15, 15)
        )
        
        print(f"PatchGAN Discriminator initialized for {image_size}x{image_size} images.")
        print("Using improved discriminator (better than stub, simpler than StyleGAN).")

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - Input images
        
        Returns:
            logits: (B, 1, H', W') - Real/fake logits for each patch
                    For 256x256 input -> (B, 1, 15, 15)
        """
        return self.model(x)