# scripts/debug_pipeline.py
import os
import torch
import sys
import torchvision

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils.config import load_config
from src.train.train_tokenizer import setup_models, setup_data

CONFIG_PATH = "configs/smoke_test.yaml"

def print_tensor_stats(name, tensor):
    """Print statistics about a tensor."""
    print(f"\n{name}:")
    print(f"  Shape: {tensor.shape}")
    print(f"  Dtype: {tensor.dtype}")
    print(f"  Device: {tensor.device}")
    print(f"  Min: {tensor.min().item():.4f}")
    print(f"  Max: {tensor.max().item():.4f}")
    if tensor.dtype in [torch.float32, torch.float64, torch.float16]:
        print(f"  Mean: {tensor.mean().item():.4f}")
        print(f"  Std: {tensor.std().item():.4f}")
    print(f"  Has NaN: {torch.isnan(tensor.float()).any().item()}")
    print(f"  Has Inf: {torch.isinf(tensor.float()).any().item()}")

def main():
    print("="*80)
    print("PIPELINE DIAGNOSTIC TOOL")
    print("="*80)
    
    # Load config and setup
    config = load_config(CONFIG_PATH)
    models = setup_models(config)
    dataloader = setup_data(config)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nRunning on device: {device}")
    
    # Get one batch
    batch = next(iter(dataloader))
    image = batch['image'].to(device)
    captions = batch['caption']
    
    print(f"\n{'='*80}")
    print("STEP 1: INPUT DATA")
    print('='*80)
    print_tensor_stats("Input Images", image)
    print(f"\nSample captions:")
    for i, cap in enumerate(captions[:3]):
        print(f"  {i}: {cap}")
    
    # Step 2: Text Encoding
    print(f"\n{'='*80}")
    print("STEP 2: TEXT ENCODING (T5)")
    print('='*80)
    with torch.no_grad():
        text_tokens, text_mask = models.t5_encoder(captions)
    print_tensor_stats("Text Tokens", text_tokens)
    print_tensor_stats("Text Mask", text_mask)
    
    # Step 3: Tokenization
    print(f"\n{'='*80}")
    print("STEP 3: TOKENIZATION (Image -> Image Tokens)")
    print('='*80)
    models.tokenizer.eval()
    with torch.no_grad():
        image_tokens = models.tokenizer(image, text_tokens, text_mask)
    print_tensor_stats("Image Tokens", image_tokens)
    
    # Step 4: Detokenization
    print(f"\n{'='*80}")
    print("STEP 4: DETOKENIZATION (Image Tokens -> Reconstructed Image)")
    print('='*80)
    models.detokenizer.eval()
    with torch.no_grad():
        rec_image = models.detokenizer(image_tokens, text_tokens, text_mask)
    print_tensor_stats("Reconstructed Images", rec_image)
    
    # Step 5: Visual Comparison
    print(f"\n{'='*80}")
    print("STEP 5: VISUAL COMPARISON")
    print('='*80)
    
    # Save comparison using torchvision
    comparison = torch.cat([image[:4].cpu(), rec_image[:4].cpu()])
    os.makedirs("outputs", exist_ok=True)
    torchvision.utils.save_image(comparison, "outputs/debug_comparison.png", nrow=4, normalize=True)
    print("Saved detailed comparison to: outputs/debug_comparison.png")
    
    # Step 6: Check intermediate layers in tokenizer
    print(f"\n{'='*80}")
    print("STEP 6: TOKENIZER INTERNALS")
    print('='*80)
    
    # Manually step through tokenizer
    with torch.no_grad():
        # Patch embedding
        patch_embeddings = models.tokenizer.patch_embedding(image)
        print_tensor_stats("Patch Embeddings (from ViT)", patch_embeddings)
        
        # Text projection
        proj_text = models.tokenizer.text_projection(text_tokens)
        print_tensor_stats("Projected Text Tokens", proj_text)
        
        # Learnable tokens
        learnable = models.tokenizer.learnable_image_tokens.unsqueeze(0).expand(image.size(0), -1, -1)
        print_tensor_stats("Learnable Image Tokens", learnable)
    
    # Step 7: Check intermediate layers in detokenizer
    print(f"\n{'='*80}")
    print("STEP 7: DETOKENIZER INTERNALS")
    print('='*80)
    
    with torch.no_grad():
        # Image token projection
        proj_img_tokens = models.detokenizer.image_token_projection(image_tokens)
        print_tensor_stats("Projected Image Tokens", proj_img_tokens)
        
        # Text projection
        proj_text_detok = models.detokenizer.text_projection(text_tokens)
        print_tensor_stats("Projected Text (Detokenizer)", proj_text_detok)
        
        # Learnable patch tokens
        learnable_patches = models.detokenizer.learnable_patch_tokens.unsqueeze(0).expand(image.size(0), -1, -1)
        print_tensor_stats("Learnable Patch Tokens", learnable_patches)
    
    print(f"\n{'='*80}")
    print("DIAGNOSTIC COMPLETE")
    print('='*80)
    print("\nKey things to check:")
    print("1. Are input images normalized correctly?")
    print("2. Are intermediate tensors showing reasonable values (not all zeros/NaN)?")
    print("3. Are the output images in the correct range?")
    print("4. Check the detailed comparison image at: outputs/debug_comparison.png")

if __name__ == "__main__":
    main()
