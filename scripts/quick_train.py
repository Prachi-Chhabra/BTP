#!/usr/bin/env python
# scripts/quick_train.py
"""
Quick training script for CPU to see the model learn.
This will train for just 5 epochs on 100 samples.
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.train.train_tokenizer import main as train_main
import sys

# Override command line args
sys.argv = ['train_tokenizer.py', '--config', 'configs/quick_train.yaml']

if __name__ == "__main__":
    print("="*80)
    print("QUICK TRAINING SESSION (CPU)")
    print("="*80)
    print("Settings:")
    print("  - Dataset: 100 abacus images")
    print("  - Epochs: 50")
    print("  - Batch size: 4")
    print("  - Iterations: 1,250 (50 epochs x 25 batches)")
    print()
    print("Expected Results:")
    print("  - Training time: 8-12 hours on CPU")
    print("  - Final loss: ~0.4-0.5")
    print("  - Image quality: Blurry but RECOGNIZABLE")
    print()
    print("What you'll see:")
    print("  [OK] Correct colors and tones")
    print("  [OK] Basic shapes visible (abacus beads, frame)")
    print("  [OK] Object positioning correct")
    print("  [--] Still somewhat blurry (need GPU for sharp results)")
    print()
    print("Monitor progress: tensorboard --logdir=runs")
    print("="*80)
    print()
    
    train_main()
