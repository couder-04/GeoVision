import matplotlib.pyplot as plt
import torch


def denormalize(image, mean, std):
    """
    Undo normalization for visualization.
    """

    image = image.clone()

    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    image = image * std + mean
    image = torch.clamp(image, 0, 1)

    return image


def visualize_batch(loader, cfg, n_images=16):
    """
    Visualize a batch from a dataloader.
    """

    images, labels = next(iter(loader))

    mean = cfg["normalization"]["mean"]
    std = cfg["normalization"]["std"]

    rows = cols = int(n_images ** 0.5)

    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))

    axes = axes.flatten()

    for i in range(n_images):

        image = denormalize(images[i], mean, std)

        axes[i].imshow(image.permute(1, 2, 0))

        axes[i].set_title(f"Label: {labels[i].item()}")

        axes[i].axis("off")

    plt.tight_layout()
    plt.show()