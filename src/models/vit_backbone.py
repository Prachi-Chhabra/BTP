import torch.nn as nn
from transformers import ViTModel
from transformers.models.vit.modeling_vit import ViTEmbeddings, ViTEncoder
import torch

def get_vit_components(vit_model_name: str, image_size: int = 256):
    """
    Loads a pre-trained ViT model and extracts its key components:
    - Patch Embedding Layer
    - Transformer Encoder Blocks
    - Position Embeddings
    """
    # Load the pre-trained ViT model configuration
    model = ViTModel.from_pretrained(vit_model_name)
    config = model.config
    
    # Update config for our 256x256 images if needed
    config.image_size = image_size 
    
    # 1. Patch Embeddings
    # We re-initialize patch_embeddings in case image_size or patch_size changed
    # from the pre-trained 'google/vit-base-patch16-224'
    patch_embeddings = ViTEmbeddings(config).patch_embeddings
    
    # 2. Transformer Encoder
    transformer_encoder = ViTEncoder(config)
    
    # 3. Position Embeddings
    # We need the position embeddings to add to our patch tokens
    # [1, num_patches + 1, hidden_dim]. +1 is for the [CLS] token.
    pos_embeddings = ViTEmbeddings(config).position_embeddings

    # Load pre-trained weights
    transformer_encoder.load_state_dict(model.encoder.state_dict())
    
    # Smart-load position embeddings (handles size mismatch if image size changes)
    # The default HF ViT pos_embed is [1, 197, 768] for 224x224 (196 patches + 1 CLS)
    if pos_embeddings.shape != model.embeddings.position_embeddings.shape:
        print(f"Warning: Interpolating position embeddings from "
              f"{model.embeddings.position_embeddings.shape} to {pos_embeddings.shape}")
        
        # Separate CLS token and patch tokens
        cls_pos_embed = model.embeddings.position_embeddings[:, 0:1, :]
        patch_pos_embed = model.embeddings.position_embeddings[:, 1:, :]
        
        # Get patch grid size (e.g., 14x14 for 224/16)
        num_patches_orig = patch_pos_embed.shape[1]
        grid_size_orig = int(num_patches_orig ** 0.5)
        
        # Reshape to 2D grid
        patch_pos_embed = patch_pos_embed.reshape(1, grid_size_orig, grid_size_orig, -1).permute(0, 3, 1, 2)
        
        # Get new grid size (e.g., 16x16 for 256/16)
        num_patches_new = pos_embeddings.shape[1] - 1
        grid_size_new = int(num_patches_new ** 0.5)

        # Interpolate
        patch_pos_embed_new = nn.functional.interpolate(
            patch_pos_embed,
            size=(grid_size_new, grid_size_new),
            mode='bicubic',
            align_corners=False
        )
        
        # Reshape back to sequence
        patch_pos_embed_new = patch_pos_embed_new.permute(0, 2, 3, 1).reshape(1, num_patches_new, -1)
        
        # Concat with CLS token
        pos_embeddings_new = torch.cat([cls_pos_embed, patch_pos_embed_new], dim=1)
        pos_embeddings.data.copy_(pos_embeddings_new)
    else:
        # No resize needed, just copy weights
        pos_embeddings.data.copy_(model.embeddings.position_embeddings.data)

    hidden_dim = config.hidden_size
    num_patches = (image_size // config.patch_size) ** 2

    return patch_embeddings, transformer_encoder, pos_embeddings, hidden_dim, num_patches