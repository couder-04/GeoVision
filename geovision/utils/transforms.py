"""
utils/transforms.py

Image transformations for EuroSAT.
"""

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def _get_interpolation(mode: str):
    """
    Convert interpolation string to torchvision InterpolationMode.
    """

    mode = mode.lower()

    if mode == "bicubic":
        return InterpolationMode.BICUBIC
    elif mode == "bilinear":
        return InterpolationMode.BILINEAR
    elif mode == "nearest":
        return InterpolationMode.NEAREST

    raise ValueError(f"Unsupported interpolation: {mode}")


def get_train_transforms(cfg):
    """
    Training augmentations.
    """

    image_cfg = cfg["image"]
    norm_cfg = cfg["normalization"]
    aug_cfg = cfg["augmentation"]

    interpolation = _get_interpolation(
        image_cfg.get("interpolation", "bicubic")
    )

    crop_cfg = aug_cfg["random_resized_crop"]
    flip_h_cfg = aug_cfg["horizontal_flip"]
    flip_v_cfg = aug_cfg["vertical_flip"]
    rotation_cfg = aug_cfg["rotation"]
    jitter_cfg = aug_cfg["color_jitter"]
    erase_cfg = aug_cfg["random_erasing"]

    return transforms.Compose([

        transforms.RandomResizedCrop(
            size=image_cfg["size"],
            scale=tuple(crop_cfg["scale"]),
            ratio=tuple(crop_cfg["ratio"]),
            interpolation=interpolation,
        ),

        transforms.RandomHorizontalFlip(
            p=flip_h_cfg["p"]
        ),

        transforms.RandomVerticalFlip(
            p=flip_v_cfg["p"]
        ),

        transforms.RandomRotation(
            degrees=tuple(rotation_cfg["degrees"]),
            interpolation=interpolation,
            fill=0,
        ),

        transforms.ColorJitter(
            brightness=jitter_cfg["brightness"],
            contrast=jitter_cfg["contrast"],
            saturation=jitter_cfg["saturation"],
            hue=jitter_cfg["hue"],
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=norm_cfg["mean"],
            std=norm_cfg["std"],
        ),

        transforms.RandomErasing(
            p=erase_cfg["p"],
            scale=tuple(erase_cfg["scale"]),
            value=erase_cfg.get("value", "random"),
        ),
    ])


def get_val_transforms(cfg):
    """
    Validation transforms.
    """

    image_cfg = cfg["image"]
    norm_cfg = cfg["normalization"]

    interpolation = _get_interpolation(
        image_cfg.get("interpolation", "bicubic")
    )

    return transforms.Compose([

        transforms.Resize(
            image_cfg["size"] + 32,
            interpolation=interpolation,
        ),

        transforms.CenterCrop(
            image_cfg["size"]
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=norm_cfg["mean"],
            std=norm_cfg["std"],
        ),
    ])


def get_test_transforms(cfg):
    """
    Test transforms.
    """

    return get_val_transforms(cfg)