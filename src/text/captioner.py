"""
Image Captioning using Google Gemini 2.0 Flash API.
Replaces BLIP for more accurate captions.
"""
import os
import io
import base64
from PIL.Image import Image
import time

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("WARNING: google-generativeai not installed. Install with: pip install google-generativeai")


class GeminiCaptioner:
    """
    Wrapper for Google Gemini 2.0 Flash API to generate image captions.
    Much more accurate than BLIP, especially for specialized objects.
    
    Free tier: 1,500 requests per day (15 requests per minute)
    Perfect for 100 sample images!
    
    Usage:
        1. Get API key from: https://aistudio.google.com/app/apikey
        2. Set environment variable: GEMINI_API_KEY=your_key_here
        3. Or pass api_key directly to __init__
    """
    
    def __init__(self, api_key: str = None, model_name: str = "gemini-2.0-flash-exp"):
        """
        Initialize Gemini captioner.
        
        Args:
            api_key: Gemini API key. If None, reads from GEMINI_API_KEY env variable
            model_name: Gemini model to use (default: gemini-2.0-flash-exp)
        """
        if not GEMINI_AVAILABLE:
            raise ImportError("google-generativeai not installed. Run: pip install google-generativeai")
        
        # Get API key
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError(
                "Gemini API key not found!\n"
                "Either:\n"
                "  1. Set environment variable: GEMINI_API_KEY=your_key\n"
                "  2. Pass api_key parameter to GeminiCaptioner()\n"
                "Get your free key at: https://aistudio.google.com/app/apikey"
            )
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)
        self.model_name = model_name
        
        # Rate limiting (15 requests per minute for free tier)
        self.request_delay = 4.0  # 4 seconds between requests (safe margin)
        self.last_request_time = 0
        
        print(f"Gemini Captioner initialized: {model_name}")
        print(f"Rate limit: ~15 requests/minute (4 second delay between requests)")
    
    def _rate_limit(self):
        """Enforce rate limiting to avoid hitting API limits."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.request_delay:
            wait_time = self.request_delay - elapsed
            time.sleep(wait_time)
        self.last_request_time = time.time()
    
    def caption(self, image: Image, prompt: str = None) -> str:
        """
        Generate a caption for a single PIL image using Gemini.
        
        Args:
            image: PIL Image object
            prompt: Optional custom prompt. If None, uses default caption prompt.
        
        Returns:
            Generated caption string
        """
        # Rate limiting
        self._rate_limit()
        
        # Default prompt for accurate, concise captions
        if prompt is None:
            prompt = (
                "Describe this image in one concise sentence. "
                "Focus on the main object or subject. "
                "Be specific about what you see. "
                "Keep it under 15 words."
            )
        
        try:
            # Generate caption
            response = self.model.generate_content([prompt, image])
            caption = response.text.strip()
            
            # Clean up caption (remove quotes, extra whitespace)
            caption = caption.strip('"\'')
            
            return caption
            
        except Exception as e:
            print(f"Error generating caption with Gemini: {e}")
            # Fallback to generic caption
            return "an image"


# Legacy BLIP captioner (kept for backwards compatibility, but not recommended)
class BlipCaptioner:
    """
    DEPRECATED: Use GeminiCaptioner instead for better accuracy.
    
    Legacy BLIP captioner - kept for backwards compatibility.
    BLIP often produces inaccurate captions, especially for specialized objects.
    """
    def __init__(self, model_name: str, device: str = "cuda"):
        print("WARNING: BlipCaptioner is deprecated and inaccurate.")
        print("Please use GeminiCaptioner instead for better results.")
        
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            import torch
        except ImportError:
            raise ImportError("transformers and torch required for BLIP. Consider using GeminiCaptioner instead.")
        
        self.device = device
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.model.eval()
        print(f"BLIP Captioner loaded on {device} (NOT RECOMMENDED - use Gemini instead).")

    def caption(self, image: Image) -> str:
        """Generates a caption for a single PIL image."""
        import torch
        inputs = self.processor(image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=75)
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption