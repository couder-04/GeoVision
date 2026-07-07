import torch.nn as nn
import torchvision.models as models

from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    DenseNet121_Weights,
    MobileNet_V3_Large_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_V2_S_Weights,
    ConvNeXt_Tiny_Weights,
    ViT_B_16_Weights,
    Swin_T_Weights,
)


# ==========================================================
# Utilities
# ==========================================================

def count_parameters(model):
    """
    Returns
    -------
    total_params
    trainable_params
    """

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


def freeze_backbone(model):
    """
    Freeze all parameters.
    """

    for param in model.parameters():
        param.requires_grad = False


def unfreeze_all(model):
    """
    Unfreeze all parameters.
    """

    for param in model.parameters():
        param.requires_grad = True


# ==========================================================
# CNNs
# ==========================================================


def build_resnet18(cfg):

    weights = (
        ResNet18_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_resnet50(cfg):

    weights = (
        ResNet50_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.resnet50(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_densenet121(cfg):

    weights = (
        DenseNet121_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.densenet121(weights=weights)

    model.classifier = nn.Linear(
        model.classifier.in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_mobilenet_v3_large(cfg):

    weights = (
        MobileNet_V3_Large_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.mobilenet_v3_large(weights=weights)

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_efficientnet_b0(cfg):

    weights = (
        EfficientNet_B0_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.efficientnet_b0(weights=weights)

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_efficientnetv2_s(cfg):

    weights = (
        EfficientNet_V2_S_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.efficientnet_v2_s(weights=weights)

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_convnext_tiny(cfg):

    weights = (
        ConvNeXt_Tiny_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.convnext_tiny(weights=weights)

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        cfg["model"]["num_classes"]
    )

    return model


# ==========================================================
# Vision Transformers
# ==========================================================


def build_vit_b16(cfg):

    weights = (
        ViT_B_16_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.vit_b_16(weights=weights)

    model.heads.head = nn.Linear(
        model.heads.head.in_features,
        cfg["model"]["num_classes"]
    )

    return model


def build_swin_tiny(cfg):

    weights = (
        Swin_T_Weights.DEFAULT
        if cfg["model"]["pretrained"]
        else None
    )

    model = models.swin_t(weights=weights)

    model.head = nn.Linear(
        model.head.in_features,
        cfg["model"]["num_classes"]
    )

    return model


# ==========================================================
# Foundation Models (Coming Soon)
# ==========================================================


def build_dinov2_vits14(cfg):
    raise NotImplementedError(
        "DINOv2 support will be added later."
    )


def build_clip_vit_b32(cfg):
    raise NotImplementedError(
        "CLIP support will be added later."
    )


# ==========================================================
# Registry
# ==========================================================


MODEL_FACTORY = {

    "resnet18": build_resnet18,

    "resnet50": build_resnet50,

    "densenet121": build_densenet121,

    "mobilenet_v3_L": build_mobilenet_v3_large,

    "efficientnet_b0": build_efficientnet_b0,

    "efficientnetv2_s": build_efficientnetv2_s,

    "convnext_tiny": build_convnext_tiny,

    "vit_b16": build_vit_b16,

    "swin_tiny": build_swin_tiny,

    "dinov2_vits14": build_dinov2_vits14,

    "clip_vit_b32": build_clip_vit_b32,

}


# ==========================================================
# Public API
# ==========================================================


def get_model(cfg):
    """
    Returns a model specified by cfg.
    """

    name = cfg["model"]["name"]

    if name not in MODEL_FACTORY:
        raise ValueError(f"Unknown model: {name}")

    model = MODEL_FACTORY[name](cfg)

    total, trainable = count_parameters(model)

    print("=" * 60)
    print(f"Model              : {name}")
    print(f"Total Parameters   : {total:,}")
    print(f"Trainable Params   : {trainable:,}")
    print("=" * 60)

    return model