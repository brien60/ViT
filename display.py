"""Display utilities for the ViT training pipeline.

Condensed from commented-out blocks in imagenet.ipynb and the original sketch
in this file: MixUp sample visualization and per-epoch metrics plotting.
"""

import torch
from torch import Tensor

import matplotlib.pyplot as plt


__all__ = ["plot_mixup_samples", "plot_training_metrics"]


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def plot_mixup_samples(
        mixed_images: Tensor,
        mixed_labels: Tensor,
        original_images: Tensor,
        original_labels: Tensor,
        class_names: list[str],
        num_samples: int = 10,
        mean: Tensor = _IMAGENET_MEAN,
        std: Tensor = _IMAGENET_STD,
) -> None:
    """Displays a grid comparing clean images, their MixUp mix partners, and the mixed results.

    Each row shows the original image of a randomly chosen sample, the image it was mixed
    with, and the MixUp result, titled with the class names and the mixing coefficients.
    Images are assumed to be normalized; they are denormalized with `mean` and `std`
    before being displayed. Samples are drawn without replacement.

    The mix partner is the previous index in the batch, matching
    `torchvision.transforms.v2.MixUp`, which mixes each sample with the rolled
    (previous) sample in the batch.

    Args:
        mixed_images: Batch of MixUp mixed images of shape (B, C, H, W)

        mixed_labels: Batch of soft labels produced by MixUp of shape (B, num_classes)

        original_images: Batch of clean images of shape (B, C, H, W)

        original_labels: Batch of clean integer labels of shape (B,)

        class_names: Sequence of class names indexed by label

        num_samples: Number of random samples to display

        mean: Per-channel mean the images were normalized with

        std: Per-channel standard deviation the images were normalized with
    """
    batch_size = len(mixed_images)

    if num_samples < 1 or num_samples > batch_size:
        raise ValueError(
            f"num_samples must be between 1 and the batch size ({batch_size}), got {num_samples}"
        )
    if not (len(mixed_labels) == len(original_images) == len(original_labels) == batch_size):
        raise ValueError(
            "mixed_images, mixed_labels, original_images, and original_labels "
            "must all have the same batch size"
        )

    plt.figure(figsize=(4, 1.6 * num_samples))

    for row, idx_tensor in enumerate(torch.randperm(batch_size)[:num_samples].tolist()):
        idx = idx_tensor
        mix_idx = (idx - 1) % batch_size

        image_1 = original_images[idx].cpu()
        image_2 = original_images[mix_idx].cpu()
        mixed_img = mixed_images[idx].cpu()

        label_1 = int(original_labels[idx].item())
        label_2 = int(original_labels[mix_idx].item())

        lambda_1 = mixed_labels[idx][label_1].item()
        lambda_2 = mixed_labels[idx][label_2].item()

        for j, (img, title) in enumerate(zip(
            [image_1, image_2, mixed_img],
            [class_names[label_1], class_names[label_2], f"({lambda_1:.2f}, {lambda_2:.2f})"]
        )):
            img = img * std + mean

            plt.subplot(num_samples, 3, 3 * row + (j + 1))
            plt.imshow(img.permute(1, 2, 0).clamp(0, 1))
            plt.axis("off")
            plt.title(title)

    plt.show()


def plot_training_metrics(
        plot_metrics: dict[str, list],
        figsize: tuple[float, float] = (12, 6),
) -> None:
    """Plots the training/validation loss and accuracy curves recorded in `plot_metrics`.

    The left panel shows train and validation loss per epoch, and the right panel
    shows train and validation accuracy per epoch.

    Args:
        plot_metrics: Dictionary mapping metric names to the list of values recorded
            for each epoch, as populated by `train_model` and `evaluate_train_and_val`

        figsize: Size of the resulting figure in inches
    """
    required = ("train_epochs", "train_losses", "val_epochs", "val_losses", "train_accs", "val_accs")
    missing = [key for key in required if not plot_metrics.get(key)]
    if missing:
        raise ValueError(
            f"plot_training_metrics needs non-empty {required} in plot_metrics; missing/empty: {missing}"
        )

    plt.figure(figsize=figsize)

    plt.subplot(121)
    plt.plot(plot_metrics["train_epochs"], plot_metrics["train_losses"], label="train loss")
    plt.plot(plot_metrics["val_epochs"], plot_metrics["val_losses"], label="val loss")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(122)
    plt.plot(plot_metrics["val_epochs"], plot_metrics["train_accs"], label="train acc")
    plt.plot(plot_metrics["val_epochs"], plot_metrics["val_accs"], label="val acc")
    plt.xlabel("Epoch")
    plt.legend()

    plt.show()
