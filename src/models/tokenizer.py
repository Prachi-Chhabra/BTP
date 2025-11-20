import torch
import torch.nn as nn
from .vit_backbone import get_vit_components
from einops import repeat

class TexTokTokenizer(nn.Module):
    """
    The TexTok Tokenizer (Encoder).
    
    This module takes an image and text tokens, and encodes them into
    a sequence of N compact image tokens.
    
    Architecture based on Figure 2 and Section 3.2 of the paper.
    """
    def __init__(self,
                 vit_model_name: str,
                 image_size: int,
                 text_hidden_dim: int,
                 num_image_tokens: int,  # N
                 output_dim: int):      # d
        super().__init__()
        
        # Get ViT components
        (
            self.patch_embed, 
            self.transformer, 
            self.pos_embed, 
            self.hidden_dim,  # D
            self.num_patches  # hw
        ) = get_vit_components(vit_model_name, image_size)

        self.num_image_tokens = num_image_tokens
        
        # N randomly-initialized learnable image tokens (L)
        # Scaled by 0.02 for better initialization stability
        self.learnable_image_tokens = nn.Parameter(
            torch.randn(1, num_image_tokens, self.hidden_dim) * 0.02
        )
        
        # --- CRITICAL FIX: Learnable Positional Embeddings for Output Tokens ---
        # This gives each of the N tokens a unique identity so they don't collapse
        self.token_pos_embed = nn.Parameter(
            torch.randn(1, num_image_tokens, self.hidden_dim) * 0.02
        )
        # -----------------------------------------------------------------------
        
        # Linear projection for text tokens (T)
        self.text_projection = nn.Linear(text_hidden_dim, self.hidden_dim)
        
        # Final projection to output dimension d
        self.output_projection = nn.Linear(self.hidden_dim, output_dim)

    def forward(self, image: torch.Tensor, text_tokens: torch.Tensor, text_mask: torch.Tensor):
        """
        Forward pass of the Tokenizer.
        
        Args:
            image: (B, C, H, W)
            text_tokens: (B, seq_len, text_hidden_dim)
            text_mask: (B, seq_len)
            
        Returns:
            image_tokens: (B, N, d)
        """
        batch_size = image.shape[0]
        
        # 1. Image Patch Tokens (P)
        # (B, C, H, W) -> (B, num_patches, D)
        patch_tokens = self.patch_embed(image)
        
        # Add position embeddings (skipping the [CLS] token)
        patch_tokens = patch_tokens + self.pos_embed[:, 1:, :] 
        
        # 2. Learnable Image Tokens (L)
        # (1, N, D) -> (B, N, D)
        learnable_tokens = repeat(self.learnable_image_tokens, '1 n d -> b n d', b=batch_size)
        
        # --- CRITICAL FIX: Add unique position embeddings to the learnable tokens ---
        # This ensures Token #1 learns something different from Token #2
        learnable_tokens = learnable_tokens + self.token_pos_embed
        # --------------------------------------------------------------------------
        
        # 3. Text Tokens (T)
        # (B, seq_len, text_dim) -> (B, seq_len, D)
        proj_text_tokens = self.text_projection(text_tokens)

        # Create attention masks
        # (B, num_patches) - all 1s
        patch_mask = torch.ones(batch_size, self.num_patches, device=image.device)
        # (B, N) - all 1s
        learnable_mask = torch.ones(batch_size, self.num_image_tokens, device=image.device)
        # text_mask is (B, seq_len)
        
        # Concatenate all tokens and masks
        # (B, num_patches + N + seq_len, D)
        combined_tokens = torch.cat([patch_tokens, learnable_tokens, proj_text_tokens], dim=1)
        
        # (B, num_patches + N + seq_len)
        combined_mask = torch.cat([patch_mask, learnable_mask, text_mask], dim=1)
        
        # Pass through the ViT transformer encoder
        transformer_output = self.transformer(combined_tokens)
        
        # Normalize output across transformer versions
        if isinstance(transformer_output, tuple):
            output_states = transformer_output[0]
        elif hasattr(transformer_output, 'last_hidden_state'):
            output_states = transformer_output.last_hidden_state
        else:
            output_states = transformer_output
        
        # Extract the states corresponding to the learnable image tokens
        # These are located after the patch tokens
        start_idx = self.num_patches
        end_idx = self.num_patches + self.num_image_tokens
        image_token_states = output_states[:, start_idx:end_idx, :]
        
        # Project to final dimension d
        final_image_tokens = self.output_projection(image_token_states)
        
        return final_image_tokens # (B, N, d)