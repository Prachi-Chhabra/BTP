import torch
import torch.nn as nn
from .vit_backbone import get_vit_components
from einops import rearrange, repeat

class TexTokDetokenizer(nn.Module):
    """
    The TexTok Detokenizer (Decoder).
    
    This module takes the N compact image tokens (Z) and text tokens (T),
    and reconstructs the original image.
    
    Architecture based on Figure 2 and Section 3.2 of the paper.
   
    """
    def __init__(self,
                 vit_model_name: str,
                 image_size: int,
                 patch_size: int,
                 text_hidden_dim: int,
                 num_image_tokens: int,  # N
                 image_token_dim: int): # d
        super().__init__()
        
        (
            _, # patch_embed not needed
            self.transformer, 
            self.pos_embed, 
            self.hidden_dim,  # D
            self.num_patches  # hw
        ) = get_vit_components(vit_model_name, image_size)

        self.patch_size = patch_size
        self.image_size = image_size
        self.num_image_tokens = num_image_tokens # Store N
        
        # hw learnable patch tokens (P')
        # --- FIX: Scaled initialization for stability ---
        self.learnable_patch_tokens = nn.Parameter(
            torch.randn(1, self.num_patches, self.hidden_dim) * 0.02
        )
        
        # --- FIX: Add positional embeddings for the N image tokens (Z) ---
        # These give the N input tokens a unique identity for the decoder
        self.token_pos_embed = nn.Parameter(
            torch.randn(1, num_image_tokens, self.hidden_dim) * 0.02
        )
        # ---------------------------------------------------------------
        
        # Linear projection for image tokens (Z)
        self.image_token_projection = nn.Linear(image_token_dim, self.hidden_dim)
        
        # Linear projection for text tokens (T')
        self.text_projection = nn.Linear(text_hidden_dim, self.hidden_dim)

        # Final projection to reconstruct patches
        patch_dim = 3 * self.patch_size * self.patch_size
        self.output_projection = nn.Linear(self.hidden_dim, patch_dim)

        # --- FIX: Initialize projection layers for stability ---
        self._init_weights()
        # -----------------------------------------------------

    def _init_weights(self):
        """Initialize projection layers."""
        for layer in [self.image_token_projection, self.text_projection, self.output_projection]:
            nn.init.normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)

    def unpatchify(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Converts a sequence of patch tokens back into an image.
        
        Args:
            patch_tokens: (B, num_patches, 3 * patch_size * patch_size)
        
        Returns:
            image: (B, 3, H, W)
        """
        # (B, num_patches, 3 * P * P) -> (B, 3, H, W)
        patches = rearrange(
            patch_tokens, 
            'b (h w) (c p1 p2) -> b c (h p1) (w p2)',
            p1=self.patch_size, 
            p2=self.patch_size,
            h=(self.image_size // self.patch_size)
        )
        return patches.contiguous() # (B, 3, H, W)

    def forward(self, image_tokens: torch.Tensor, text_tokens: torch.Tensor, text_mask: torch.Tensor):
        """
        Forward pass of the Detokenizer.
        
        Args:
            image_tokens: (B, N, d) - Output from Tokenizer
            text_tokens: (B, seq_len, text_hidden_dim)
            text_mask: (B, seq_len)
            
        Returns:
            reconstructed_image: (B, C, H, W)
        """
        batch_size = image_tokens.shape[0]
        
        # 1. Learnable Patch Tokens (P')
        # (1, hw, D) -> (B, hw, D)
        learnable_tokens = repeat(self.learnable_patch_tokens, '1 n d -> b n d', b=batch_size)
        # Add position embeddings (skipping the [CLS] token)
        # These are the *pixel-space* positional embeddings
        learnable_tokens = learnable_tokens + self.pos_embed[:, 1:, :] 
        
        # 2. Image Tokens (Z)
        # (B, N, d) -> (B, N, D)
        proj_image_tokens = self.image_token_projection(image_tokens)
        
        # --- FIX: Add positional embeddings to the image tokens (Z) ---
        # This allows the transformer to learn "Z-token[i] maps to Patch-token[i]"
        proj_image_tokens = proj_image_tokens + self.token_pos_embed
        # ------------------------------------------------------------
        
        # 3. Text Tokens (T')
        # (B, seq_len, text_dim) -> (B, seq_len, D)
        proj_text_tokens = self.text_projection(text_tokens)

        # Create attention masks
        # (B, hw) - all 1s
        patch_mask = torch.ones(batch_size, self.num_patches, device=image_tokens.device)
        # (B, N) - all 1s
        image_token_mask = torch.ones(batch_size, self.num_image_tokens, device=image_tokens.device)
        
        # Concatenate all tokens and masks
        # (B, hw + N + seq_len, D)
        combined_tokens = torch.cat([learnable_tokens, proj_image_tokens, proj_text_tokens], dim=1)
        
        # (B, hw + N + seq_len)
        combined_mask = torch.cat([patch_mask, image_token_mask, text_mask], dim=1)

        # Pass through the ViT transformer encoder
        transformer_output = self.transformer(combined_tokens)
        
        # Normalize output across transformer versions
        if isinstance(transformer_output, tuple):
            output_states = transformer_output[0]
        elif hasattr(transformer_output, 'last_hidden_state'):
            output_states = transformer_output.last_hidden_state
        else:
            # Assume the encoder returned the hidden states tensor directly
            output_states = transformer_output
        
        # Extract the states corresponding to the learnable patch tokens
        # These are the first 'num_patches' tokens
        output_patch_tokens = output_states[:, :self.num_patches, :]
        
        # Project to patch dimension (B, hw, 3*P*P)
        reconstructed_patches = self.output_projection(output_patch_tokens)
        
        # Unpatchify to get the final image
        reconstructed_image = self.unpatchify(reconstructed_patches)
        
        # Apply tanh to constrain output to [-1, 1] range (matching input normalization)
        reconstructed_image = torch.tanh(reconstructed_image)
        
        return reconstructed_image