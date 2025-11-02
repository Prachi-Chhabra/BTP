# Flickr30k Dataset - Quick Start Guide

## ✅ Setup Complete!

Your TexTok project is now configured to use the **Flickr30k** dataset with 31,783 images and captions.

### Current Configuration

- **Images**: `datasets/flickr30k_images/flickr30k_images/` (31,783 JPG files)
- **Captions**: `datasets/flickr30k_images/results.csv` (parsed automatically)
- **Caption Format**: Each image has 5 captions; the dataset uses the first one (comment_number=0)

### Quick Start

#### 1. Test Dataset (Already Verified ✅)
```powershell
python scripts/test_flickr_dataset.py
```

Expected output:
- ✅ Dataset loaded successfully!
- Total samples: 31783
- Sample captions showing proper text (not just "0")

#### 2. Run Smoke Test (10 iterations)
```powershell
python scripts/run_smoke_test.py --config configs/flickr_train.yaml
```

This verifies the entire training pipeline works.

#### 3. Start Full Training
```powershell
python -m src.train.train_tokenizer --config configs/flickr_train.yaml
```

**Training Configuration** (from `configs/flickr_train.yaml`):
- Batch size: 8
- Epochs: 100
- Image size: 256×256
- Device: CUDA (falls back to CPU automatically)
- All 31,783 images

### Training on a Subset

For faster experimentation, edit `configs/flickr_train.yaml`:

```yaml
dataset:
  max_samples: 1000  # Use only first 1000 images
```

Then run training as normal. Great for:
- Quick testing on CPU
- Debugging the pipeline
- Verifying convergence

### Dataset Format Details

**results.csv structure:**
```
image_name| comment_number| comment
1000092795.jpg| 0| Two young guys with shaggy hair look at their hands...
1000092795.jpg| 1| Two young , White males are outside near many bushes .
...
```

- **Delimiter**: Pipe `|` with spaces
- **Multiple Captions**: Each image has 5 captions (comment_number: 0-4)
- **Dataset Uses**: Only the first caption (comment_number=0)

### Files Updated

1. ✅ `src/data/dataset.py` - Added `FlickrCaptionDataset` class with proper CSV parsing
2. ✅ `configs/flickr_train.yaml` - Configured with correct paths
3. ✅ `src/train/train_tokenizer.py` - Updated to support both Flickr and ImageNet datasets
4. ✅ `scripts/test_flickr_dataset.py` - Test script to verify dataset loading

### Files Removed

- ❌ `datasets/archive/` - Old ImageNet samples
- ❌ `data/captions/` - Old JSON captions
- ❌ `scripts/prepare_captions.py` - No longer needed
- ❌ `scripts/prepare_captions_sample.py` - No longer needed
- ❌ `scripts/test_gemini_captioner.py` - No longer needed

### Next Steps

1. **Smoke Test First** (Recommended)
   ```powershell
   python scripts/run_smoke_test.py --config configs/flickr_train.yaml
   ```
   
2. **Start Training**
   ```powershell
   python -m src.train.train_tokenizer --config configs/flickr_train.yaml
   ```

3. **Monitor Progress**
   - Training logs: `outputs/flickr/`
   - Checkpoints: `outputs/checkpoints/flickr/`
   - TensorBoard: `runs/flickr/`

### Troubleshooting

**Issue**: Out of Memory (OOM)
- **Solution**: Reduce batch size in `configs/flickr_train.yaml` (try 4 or 2)

**Issue**: Training too slow on CPU
- **Solution**: Reduce `max_samples` to 500 or 1000 for testing

**Issue**: Dataset not found
- **Check**: Paths in `configs/flickr_train.yaml` match your folder structure
- **Verify**: Run `python scripts/test_flickr_dataset.py` to diagnose

---

**Ready to train!** 🚀
