"""Fine-tune the ImageNet-pretrained ViT on CIFAR-10.

Inspired by cifar10.ipynb: same 80/20 train/val split (seed 42), same
augmentations, MixUp, eval cadence, and CIFAR mean/std normalization.

The checkpoint is the refactored 150-epoch ImageNet run
(67.5% val accuracy): embd 192, 3 heads, 10 encoders, patch 16,
224x224 inputs, 1000-class head. Fine-tuning keeps that architecture
exactly and upsamples CIFAR-10 images from 32x32 to 224x224 so the
patch conv and positional embeddings load unchanged; only the
classifier head (192 -> 10) is re-initialized. The optimizer and LR
schedule start fresh at a lower peak LR than pretraining.

Examples:
    # Fine-tune the 150-epoch checkpoint, defaults
    python cifar10_finetune.py

    # Shorter / lower-LR fine-tune
    python cifar10_finetune.py --epochs 10 --lr 1e-4 --name cifar_ft_lr1e-4
"""

import argparse
import math
import time
from pathlib import Path

import torch
import wandb
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2
from tqdm import tqdm

from eval import evaluate_train_and_val, test_model
from train import TrainingConfig, build_adamw, train_model
from vit import ViT, ViTConfig

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
DEFAULT_CHECKPOINT = "saved_checkpoints/imagenet_vit_150_refactored_150_epochs.pt"

# Architecture is fixed by the checkpoint
ARCH = dict(n_heads=3, embd_size=192, patch_size=16, num_encoders=10,
            dropout=0.1, input_shape=(224, 224, 3), output_size=10)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune the ImageNet ViT on CIFAR-10")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                   help="ImageNet checkpoint to fine-tune from")
    
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-1)

    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=16)

    p.add_argument("--name", type=str, default=None,
                   help="W&B run name; if omitted, wandb generates one")

    return p.parse_args()


def load_pretrained_weights(model: torch.nn.Module, checkpoint_path: str) -> None:
    """Load ImageNet weights into a fresh 10-class model.

    The checkpoint was saved from a torch.compile'd model, so keys carry
    an ``_orig_mod.`` prefix; strip it. The 1000-class classifier head
    does not match the 10-class head and is left at its fresh init.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()}
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}

    incompatible = model.load_state_dict(state, strict=False)
    assert set(incompatible.missing_keys) == {
        "classifier.linear.weight", "classifier.linear.bias"
    }, f"unexpected missing keys: {incompatible.missing_keys}"
    assert not incompatible.unexpected_keys, (
        f"unexpected keys in checkpoint: {incompatible.unexpected_keys}"
    )
    print(f"Loaded {len(state)} pretrained tensors from {checkpoint_path} "
          f"(epoch {checkpoint['epoch']}); classifier head re-initialized for 10 classes.")


def save_finetune_checkpoint(epoch: int, model: torch.nn.Module,
                             optimizer: torch.optim.Optimizer,
                             global_step: int,
                             plot_metrics: dict[str, list]) -> None:
    path = Path(f"checkpoints/cifar10_finetune_{epoch + 1}.pt")
    path.parent.mkdir(exist_ok=True)
    torch.save({
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "plot_metrics": plot_metrics,
        "wandb_run_id": wandb.run.id if wandb.run is not None else None,
    }, path)


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    val_transform = v2.Compose([
        v2.ToImage(),
        v2.Resize(size=224, interpolation=v2.InterpolationMode.BICUBIC),
        v2.ToDtype(dtype=torch.float32, scale=True),
        v2.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
    ])

    train_transform = v2.Compose([
        v2.RandomCrop(size=32, padding=2),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=10),
        # Upsample to the checkpoint's 224x224 input size before ToImage.
        v2.Resize(size=224, interpolation=v2.InterpolationMode.BICUBIC),
        # uint8 -> float32 conversion and normalization happen on the GPU
        # in train_model (TrainingConfig mean/std below).
        v2.ToImage(),
    ])

    mixup = v2.MixUp(alpha=1.0, num_classes=10)

    train_dataset = CIFAR10(root="data", train=True, transform=train_transform,
                            download=True)
    val_dataset = CIFAR10(root="data", train=True, transform=val_transform,
                          download=True)
    test_dataset = CIFAR10(root="data", train=False, transform=val_transform,
                           download=True)

    val_ratio = 0.2
    num_val_samples = int(val_ratio * len(train_dataset))
    num_train_samples = len(train_dataset) - num_val_samples

    indices = torch.randperm(len(train_dataset))
    train_indices, val_indices = indices[:num_train_samples], indices[num_train_samples:]

    train_dataset = Subset(train_dataset, train_indices)
    clean_train_dataset = Subset(val_dataset, train_indices)
    val_dataset = Subset(val_dataset, val_indices)

    train_dataloader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True
    )
    clean_train_dataloader = DataLoader(
        clean_train_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")

    base_model = ViT(ViTConfig(**ARCH)).to(device)
    load_pretrained_weights(base_model, args.checkpoint)
    model = torch.compile(base_model) if device == "cuda" else base_model

    steps_per_epoch = math.ceil(num_train_samples / args.batch_size)
    lr_scheduler_config = {
        "global_step": 1,
        "warmup_steps": args.warmup_epochs * steps_per_epoch,
        "total_steps": args.epochs * steps_per_epoch,
        "min_lr": args.min_lr,
        "max_lr": args.lr,
    }

    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    optimizer = build_adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    plot_metrics = {
        "train_losses": [], "val_losses": [],
        "train_accs": [], "val_accs": [],
        "train_epochs": [], "val_epochs": [],
    }

    wandb.init(
        project="cifar10-vit_ft",
        name=args.name,
        config={
            "checkpoint": args.checkpoint,
            "n_heads": ARCH["n_heads"],
            "embd_size": ARCH["embd_size"],
            "patch_size": ARCH["patch_size"],
            "num_encoders": ARCH["num_encoders"],
            "epochs": args.epochs,
            "warmup_epochs": args.warmup_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "dropout": ARCH["dropout"],
            "weight_decay": args.weight_decay,
        },
    )
    wandb.define_metric("epoch")
    wandb.define_metric("*", step_metric="epoch")
    wandb.define_metric("global_step", hidden=True)
    wandb.define_metric("lr", step_metric="global_step")

    training_config = TrainingConfig(
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        lr_scheduler_config=lr_scheduler_config,
        mixup=mixup,
        grad_accum_steps=1,
        mean=CIFAR_MEAN,
        std=CIFAR_STD,
    )

    for epoch in range(args.epochs):
        pbar = tqdm(total=num_train_samples, unit="samples",
                    desc=f"Epoch: {epoch + 1}")
        start = time.perf_counter()
        # bf16 autocast backward is unsupported on CPU; GPU default is fine.
        train_model(model, train_dataloader, training_config, pbar, plot_metrics,
                    autocast=(device == "cuda"))
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if wandb.run is not None:
            wandb.log({
                "epoch": epoch + 1,
                "train/loss": plot_metrics["train_losses"][-1],
                "images per s": num_train_samples / elapsed,
            })

        if epoch == 0 or (epoch + 1) % 5 == 0:
            evaluate_train_and_val(
                model, clean_train_dataloader, val_dataloader,
                num_train_samples, num_val_samples,
                loss_fn, device, epoch, plot_metrics,
            )
            if wandb.run is not None:
                wandb.log({
                    "train/accuracy": plot_metrics["train_accs"][-1],
                    "val/loss": plot_metrics["val_losses"][-1],
                    "val/accuracy": plot_metrics["val_accs"][-1],
                })
            print(f"Epoch: {epoch + 1} | "
                  f"train_loss: {plot_metrics['train_losses'][-1]:.4f} | "
                  f"train_acc: {plot_metrics['train_accs'][-1]:.2f} | "
                  f"val_loss: {plot_metrics['val_losses'][-1]:.4f} | "
                  f"val_acc: {plot_metrics['val_accs'][-1]:.2f} | "
                  f"lr: {optimizer.param_groups[0]['lr']:.6f}")
            save_finetune_checkpoint(
                epoch, model, optimizer, lr_scheduler_config["global_step"],
                plot_metrics,
            )

    if wandb.run is not None:
        wandb.finish()

    test_model(model, test_dataloader, loss_fn, device)


if __name__ == "__main__":
    main()
