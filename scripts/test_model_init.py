"""Smoke-test model initialization for tokenizer/detokenizer/t5 encoder."""
import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import load_config
from src.train.train_tokenizer import setup_models


def main():
    cfg = load_config('configs/train_tokenizer.yaml')
    print('Loading models (this may download weights) ...')
    models = setup_models(cfg)
    print('Initialized models:')
    for k, v in models.items():
        print(' -', k, type(v))
    print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu')


if __name__ == '__main__':
    main()
