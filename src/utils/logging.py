import torch
import wandb
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
from ..data.transforms import unnormalize_image

class Logger:
    """
    A simple logger that abstracts away W&B and TensorBoard.
    """
    def __init__(self, config: dict):
        self.config = config.get('logging', {})
        self.provider = self.config.get('provider')

        if self.provider == 'wandb':
            wandb.init(
                project=self.config['project_name'],
                config=config # Log the entire config
            )
        elif self.provider == 'tensorboard':
            log_dir = self.config.get('log_dir', 'runs/default_run')
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None
            print("No logger provider specified. Logging to console only.")

    def log_metrics(self, metrics: dict, step: int):
        if self.provider == 'wandb':
            wandb.log(metrics, step=step)
        elif self.provider == 'tensorboard':
            for key, val in metrics.items():
                self.writer.add_scalar(key, val, step)
        else:
            print(f"Step {step}: {metrics}")

    def log_images(self, tag: str, images: list, step: int):
        """
        Logs a grid of images.

        Args:
            tag: Name for the image log (e.g., "Reconstructions")
            images: A list of (B, C, H, W) tensors.
        """
        # Unnormalize images for logging
        images = [unnormalize_image(img.detach().cpu()) for img in images]
        grid = make_grid(torch.cat(images, dim=0), nrow=images[0].shape[0])

        if self.provider == 'wandb':
            wandb.log({tag: wandb.Image(grid)}, step=step)
        elif self.provider == 'tensorboard':
            self.writer.add_image(tag, grid, step)

    def watch(self, models: list):
        if self.provider == 'wandb':
            for model in models:
                wandb.watch(model)

    def close(self):
        if self.provider == 'wandb':
            wandb.finish()
        elif self.provider == 'tensorboard':
            self.writer.close()