from torchvision import transforms

def get_train_transforms(image_size: int):
    """
    Standard image transformations for training.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

def get_eval_transforms(image_size: int):
    """
    Standard image transformations for evaluation (no augmentation).
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

def unnormalize_image(tensor):
    """Reverses the ToTensor and Normalize transforms."""
    tensor = tensor * 0.5 + 0.5
    tensor = tensor.clamp(0, 1)
    return tensor