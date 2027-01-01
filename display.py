"""Display utilities for the ViT training pipeline.

Condensed from commented-out blocks in imagenet.ipynb and the original sketch
in this file: MixUp sample visualization and per-epoch metrics plotting.
"""

import math

import torch
from torch import Tensor

import matplotlib.pyplot as plt


__all__ = ["plot_mixup_samples", "plot_training_metrics",
           "plot_augmented_images", "plot_predictions"]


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

    plt.figure(figsize=(8, 2.0 * num_samples))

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


def plot_augmented_images(
        clean_dataset,
        augmented_dataset,
        num_samples: int = 10,
        class_names: list[str] | None = None,
        mean: Tensor = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1),
        std: Tensor = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1),
        figsize: tuple[float, float] | None = None,
) -> None:
    """Displays a grid comparing clean images with their augmented counterparts.

    Each row shows the clean (unaugmented) image on the left and the
    augmented image of the same sample on the right, drawn from the same
    index in both datasets. Samples are drawn without replacement. When
    `class_names` is given, each row's titles include the sample's class;
    the first row's titles start with "Original" and "Augmented" to label
    the two columns.

    The two datasets must yield the same samples at the same indices, with
    different transforms: `clean_dataset` yields normalized float tensors
    (denormalized here with `mean` and `std` before display), while
    `augmented_dataset` yields uint8 tensors (scaled to [0, 1] before
    display).

    Args:
        clean_dataset: Dataset yielding normalized float tensors of shape (C, H, W)
        augmented_dataset: Dataset yielding uint8 tensors of shape (C, H, W)
            for the same samples at the same indices
        num_samples: Number of sample pairs to display
        class_names: Sequence of class names indexed by label; when given,
            each row is labeled with the sample's class
        mean: Per-channel mean the clean images were normalized with
        std: Per-channel standard deviation the clean images were normalized with
        figsize: Size of the resulting figure in inches. If None, the width
            is 8 inches and the height scales with `num_samples` (2 inches
            per row), defaulting to (8, 20) at the default `num_samples=10`.
    """
    if num_samples < 1 or num_samples > len(clean_dataset):
        raise ValueError(
            f"num_samples must be between 1 and the dataset size ({len(clean_dataset)}), "
            f"got {num_samples}"
        )
    if len(clean_dataset) != len(augmented_dataset):
        raise ValueError(
            "clean_dataset and augmented_dataset must have the same length, "
            f"got {len(clean_dataset)} and {len(augmented_dataset)}"
        )

    if figsize is None:
        figsize = (6.0, 2.0 * num_samples)

    plt.figure(figsize=figsize)

    for row, idx in enumerate(torch.randperm(len(clean_dataset))[:num_samples].tolist()):
        clean_img, label = clean_dataset[idx]
        augmented_img, _ = augmented_dataset[idx]

        clean_img = clean_img * std + mean
        augmented_img = augmented_img.float() / 255.0

        for j, (img, column) in enumerate([(clean_img, "Original"), (augmented_img, "Augmented")]):
            plt.subplot(num_samples, 2, 2 * row + (j + 1))
            plt.imshow(img.permute(1, 2, 0).clamp(0, 1))
            plt.axis("off")
            if class_names is not None:
                title = class_names[label]
                if row == 0:
                    title = f"{column}:\n\n{title}"
                plt.title(title)
            elif row == 0:
                plt.title(column)

    plt.show()


def plot_predictions(
        model,
        dataset,
        device: str,
        class_names: list[str],
        num_samples: int = 20,
        cols: int = 5,
        mean: Tensor = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1),
        std: Tensor = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1),
        figsize: tuple[float, float] | None = None,
) -> None:
    """Displays a grid of test images with their actual and predicted labels.

    Randomly samples `num_samples` images from `dataset` (without
    replacement), runs them through `model` in eval mode, and shows each
    image titled with its actual and predicted class names. The dataset
    must yield normalized float tensors of shape (C, H, W), which are
    denormalized with `mean` and `std` before display.

    # TODO: specify what dataset the mean and stds are

    Args:
        model: Model to predict on
        dataset: Dataset yielding (normalized image, label) pairs
        device: Device on which the model is stored
        class_names: Sequence of class names indexed by label
        num_samples: Number of images to display
        cols: Number of columns in the grid
        mean: Per-channel mean the images were normalized with
        std: Per-channel standard deviation the images were normalized with
        figsize: Size of the resulting figure in inches. If None, the size
            scales with the grid: 2 inches per column and 2.5 inches per row,
            defaulting to (10, 10) at the default `num_samples=20`, `cols=5`.
    """
    if num_samples < 1 or num_samples > len(dataset):
        raise ValueError(
            f"num_samples must be between 1 and the dataset size ({len(dataset)}), "
            f"got {num_samples}"
        )
    if cols < 1:
        raise ValueError(f"cols must be at least 1, got {cols}")

    rows = math.ceil(num_samples / cols)
    if figsize is None:
        figsize = (2.0 * cols, 2.5 * rows)

    plt.figure(figsize=figsize)

    model.eval()
    with torch.inference_mode():
        for i, idx in enumerate(torch.randperm(len(dataset))[:num_samples].tolist()):
            img, label = dataset[idx]
            pred = model(img.unsqueeze(0).to(device))
            pred_index = torch.argmax(pred).item()

            img = img * std + mean

            plt.subplot(rows, cols, i + 1)
            plt.imshow(img.permute(1, 2, 0).clamp(0, 1))
            plt.axis("off")
            plt.title(
                f"Actual: {class_names[label]}\nPred: {class_names[pred_index]}",
                fontsize=10
            )

    plt.show()