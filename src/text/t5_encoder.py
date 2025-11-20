import torch
import torch.nn as nn
from transformers import T5EncoderModel, T5Tokenizer
from typing import List, Tuple

class FrozenT5Encoder(nn.Module):
    """
    A wrapper for the T5 text encoder (e.g., flan-t5-base) that freezes
    its parameters and provides a simple interface to get text embeddings.
    
    This fulfills the requirement of using a frozen text encoder.
   
    """
    def __init__(self, model_name: str = 'google/flan-t5-base', device: str = 'cuda'):
        super().__init__()
        self.tokenizer = T5Tokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = T5EncoderModel.from_pretrained(model_name, local_files_only=True)
        self.device = device
        
        # Freeze the model parameters
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.model.to(self.device)
        self.model.eval()

    def _tokenize(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenizes a batch of text strings."""
        inputs = self.tokenizer(
            texts,
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=128 # As per paper
        )
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        return input_ids, attention_mask

    @torch.no_grad()
    def forward(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gets text embeddings and attention mask for a list of captions.
        
        Args:
            texts: A list of strings (captions).
            
        Returns:
            A tuple of (embeddings, attention_mask):
            - embeddings: (batch_size, seq_len, hidden_dim)
            - attention_mask: (batch_size, seq_len)
        """
        input_ids, attention_mask = self._tokenize(texts)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # We use the last hidden state as the text tokens
        embeddings = outputs.last_hidden_state
        return embeddings, attention_mask