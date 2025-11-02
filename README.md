# TexTok: Language-Guided Image Tokenization

This project implements the TexTok autoencoder pipeline as described in the paper "Language-Guided Image Tokenization for Generation" (Zha et al., 2025).

The core of this project is a text-conditioned autoencoder:
1.  **Tokenizer**: A ViT-based encoder that compresses an image $I$ and a text caption $T$ into a small set of latent image tokens $Z$.
2.  **Detokenizer**: A ViT-based decoder that reconstructs the image $\hat{I}$ from the latent tokens $Z$ and the same caption $T$.

This implementation is designed to reproduce the autoencoder training (Phase 1). The subsequent training of a generator (like DiT) on the learned tokens $Z$ is a separate step (Phase 2).

## 🚀 Setup

### 1. Environment

You can use either Conda (recommended) or pip.

**Conda:**
```bash
conda env create -f environment.yml
conda activate textok