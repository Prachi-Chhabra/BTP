# Using Flickr Dataset with TexTok

This guide explains how to use the Flickr30k dataset with the TexTok autoencoder.

## Dataset Setup

### 1. Download the Flickr30k Dataset

Download from: https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset

The dataset contains:
- `flickr30k_images/` - Folder with ~30,000 images
- `results.csv` - File with captions (each image has 5 captions)

### 2. Extract and Place in Project

Extract the downloaded dataset and place it in your project:

```
tex_tok_project/
├── datasets/
│   ├── flickr30k_images/        # Image folder (*.jpg files)
│   │   ├── 1000092795.jpg
│   │   ├── 10002456.jpg
│   │   └── ...
│   └── results.csv              # Optional: if you want to use CSV format
```

Alternatively, you can place the dataset anywhere and update the paths in `configs/flickr_train.yaml`.

### 3. Update Configuration

Edit `configs/flickr_train.yaml` to point to your dataset location:

```yaml
dataset:
  name: "flickr"
  images_dir: "datasets/flickr30k_images"  # Path to image folder
  captions_dir: "datasets/flickr30k_images"  # Path containing results.csv
  max_samples: null  # Use all images, or set to e.g. 1000 for testing
```

## Testing the Dataset

Before training, verify the dataset loads correctly:

```powershell
python scripts/test_flickr_dataset.py
```

This will:
- Check if the dataset paths exist
- Load the dataset and verify images and captions
- Display sample information
- Confirm the pipeline is ready

Expected output:
```
============================================================
Testing Flickr Dataset Loading
============================================================

Images directory: datasets/flickr30k_images
Captions directory: datasets/flickr30k_images
Images dir exists: True
Captions dir exists: True

Found 31783 images in datasets/flickr30k_images
Loading captions from datasets/flickr30k_images\results.csv
Loaded 31783 images with captions

✅ Dataset loaded successfully!
   Total samples: 31783
```

## Training

### Quick Smoke Test (10 iterations)

Test that the entire pipeline works:

```powershell
python scripts/run_smoke_test.py --config configs/flickr_train.yaml
```

This runs 10 training iterations and saves sample reconstructions to verify everything is working.

### Full Training

Start training with:

```powershell
python -m src.train.train_tokenizer --config configs/flickr_train.yaml
```

Training parameters (from `configs/flickr_train.yaml`):
- **Batch size**: 8 (reduce if you get OOM errors)
- **Epochs**: 100
- **Image size**: 256x256
- **Device**: CUDA (auto-falls back to CPU)

### Training with Subset (Recommended for Testing)

To train on a smaller subset first (e.g., 1000 images):

Edit `configs/flickr_train.yaml`:
```yaml
dataset:
  max_samples: 1000  # Use only first 1000 images
```

This is useful for:
- Quick iteration and debugging
- CPU-only training (smaller dataset = faster)
- Verifying the pipeline before full training

## Dataset Structure

The `FlickrCaptionDataset` class (in `src/data/dataset.py`) supports two caption formats:

### Format 1: results.csv (Recommended)
```
image_name|comment_number|comment
1000092795.jpg|0|Two young guys with shaggy hair look at their hands while hanging out in the yard .
1000092795.jpg|1|Two young, White males are outside near many bushes.
...
```

The dataset will use the first caption (comment_number=0) for each image.

### Format 2: Individual text files
If `results.csv` doesn't exist, it looks for individual caption files:
```
datasets/
├── flickr30k_images/
│   ├── 1000092795.jpg
│   ├── 1000092795.txt  # Contains caption for the image
│   └── ...
```

## Outputs

Training outputs are saved to:
- **Checkpoints**: `outputs/checkpoints/flickr/`
- **Logs**: `outputs/flickr/`
- **TensorBoard**: `runs/flickr/`
- **Sample reconstructions**: Saved during training

## Troubleshooting

### "Dataset is empty" error

Check:
1. Dataset paths in `configs/flickr_train.yaml` are correct
2. Images exist in the `images_dir` folder
3. `results.csv` exists in `captions_dir` OR individual .txt files exist

### Out of Memory (OOM) errors

Reduce batch size in `configs/flickr_train.yaml`:
```yaml
training:
  batch_size: 4  # or even 2 for very limited memory
```

### Slow training on CPU

Use a smaller subset:
```yaml
dataset:
  max_samples: 500  # Train on just 500 images
```

Or reduce epochs:
```yaml
training:
  epochs: 20  # Instead of 100
```

## Migration from ImageNet

The old ImageNet-based dataset is deprecated. Changes made:

1. ✅ Removed `datasets/archive/` (old ImageNet samples)
2. ✅ Removed `data/captions/` (old JSON captions)
3. ✅ Removed caption generation scripts (not needed with Flickr)
4. ✅ Created `FlickrCaptionDataset` class
5. ✅ Updated training scripts to support both datasets
6. ✅ Created new config: `configs/flickr_train.yaml`

The old `ImageNetCaptionDataset` class is still available for backward compatibility but is deprecated.
