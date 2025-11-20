import os
import torch
from torch.utils.data import DataLoader
import torchvision

# add src to path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import load_config, deep_update
from src.data.dataset import FlickrCaptionDataset
from src.data.transforms import get_eval_transforms
from src.train.train_tokenizer import setup_models

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    ckpt = "outputs/checkpoints/flickr_4k/latest.pth"
    cfg = "configs/flickr_eval.yaml"

    print("Loading config", cfg)
    eval_config = load_config(cfg)

    print("Loading checkpoint", ckpt)
    checkpoint = torch.load(ckpt, map_location=DEVICE)
    train_config = checkpoint.get('config', {})
    config = deep_update(train_config, eval_config)

    print("Setting up models")
    models = setup_models(config)
    # load weights
    if 'models' in checkpoint:
        models.tokenizer.load_state_dict(checkpoint['models']['tokenizer'])
        models.detokenizer.load_state_dict(checkpoint['models']['detokenizer'])
    else:
        models.tokenizer.load_state_dict(checkpoint.get('tokenizer_state_dict', {}))
        models.detokenizer.load_state_dict(checkpoint.get('detokenizer_state_dict', {}))

    models.tokenizer.to(DEVICE)
    models.detokenizer.to(DEVICE)
    models.t5_encoder.to(DEVICE)

    models.tokenizer.eval()
    models.detokenizer.eval()
    models.t5_encoder.eval()

    transforms = get_eval_transforms(config['data']['image_size'])
    ds = FlickrCaptionDataset(
        images_dir=config['dataset']['images_dir'],
        captions_dir=config['dataset']['captions_dir'],
        transform=transforms,
        max_samples=32
    )
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

    batch = next(iter(dl))
    imgs = batch['image'].to(DEVICE)  # (B, C, H, W)
    caps = batch['caption']

    print('Batch captions sample:', caps[:3])

    with torch.no_grad():
        text_tokens, text_mask = models.t5_encoder(caps)
        image_tokens = models.tokenizer(imgs, text_tokens, text_mask)
        recs = models.detokenizer(image_tokens, text_tokens, text_mask)

    # Move to cpu and unnormalize
    imgs_u = (imgs * 0.5 + 0.5).clamp(0,1).cpu()
    recs_u = (recs * 0.5 + 0.5).clamp(0,1).cpu()

    os.makedirs('outputs/debug_recon/orig', exist_ok=True)
    os.makedirs('outputs/debug_recon/rec', exist_ok=True)

    for i in range(imgs_u.size(0)):
        torchvision.utils.save_image(imgs_u[i], f'outputs/debug_recon/orig/orig_{i:02d}.png')
        torchvision.utils.save_image(recs_u[i], f'outputs/debug_recon/rec/rec_{i:02d}.png')

    # Print stats
    import numpy as np
    imgs_np = imgs_u.numpy()
    recs_np = recs_u.numpy()

    for i in range(imgs_np.shape[0]):
        im = imgs_np[i]
        rc = recs_np[i]
        print(f"Sample {i}: orig mean={im.mean():.4f} std={im.std():.4f} ; rec mean={rc.mean():.4f} std={rc.std():.4f}")

    # Pairwise L2 between recs
    recs_flat = recs_np.reshape(recs_np.shape[0], -1)
    from scipy.spatial.distance import pdist, squareform
    dists = squareform(pdist(recs_flat, metric='euclidean'))
    print('Pairwise L2 distances between reconstructions:\n', dists)

    # Check if reconstructions are identical (very small std of differences)
    diffs = recs_np - recs_np.mean(axis=0)
    print('Reconstruction per-pixel variance:', diffs.var())

if __name__ == '__main__':
    main()
