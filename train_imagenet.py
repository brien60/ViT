"""Train the from-scratch ViT on ImageNet-1k.

Extracted from imagenet.ipynb (previously the only entry point). Same
transforms, dataloaders, LR schedule, eval cadence, and checkpointing;
hyperparameters are CLI flags instead of notebook cell variables.

Examples:
    # Reproduce the 3e-3 / 100-epoch run
    python train_imagenet.py

    # Next run: stretched schedule at the proven peak LR
    python train_imagenet.py --epochs 150 --name deeper_dropout_0.1_bs_4096_lr_3e-3_ep150

    # Resume an interrupted run
    python train_imagenet.py --resume checkpoints/imagenet_vit_50.pt

    # Benchmark dataloader throughput (no training)
    python train_imagenet.py --benchmark-dataloader

    # Benchmark GPU throughput on dummy data (no dataloader, no training)
    python train_imagenet.py --benchmark-gpu

    # Profile per-batch retrieval latency and per-stage timings (no training)
    python train_imagenet.py --profile-dataloader --profile-plot
"""

import argparse
import math
import time
import warnings

import torch
import wandb
from datasets import load_dataset
from datasets.arrow_dataset import Dataset as HFDataset
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from eval import evaluate_train_and_val
from profiler import benchmark_dataloader_throughput, benchmark_gpu_throughput, profile_dataloader
from train import (
    TrainingConfig,
    build_adamw,
    load_checkpoint_config,
    resume_training_from_checkpoint,
    save_checkpoint,
    train_model,
)
from vit import ViT, ViTConfig

warnings.filterwarnings("ignore", message="Corrupt EXIF data.*", category=UserWarning)
warnings.filterwarnings("ignore", message="Metadata Warning*", category=UserWarning)
warnings.filterwarnings("ignore", message="Truncated File Read*", category=UserWarning)

# Defaults for the flags that can be restored from a checkpoint's stored
# run config on --resume. parse_args leaves them as None so an omitted flag
# is distinguishable from an explicitly passed one.
DEFAULTS = {
    "num_encoders": 10,
    "embd_size": 192,
    "n_heads": 3,
    "patch_size": 16,
    "n_loops": 1,
    "loop_start": 3,
    "loop_end": 6,
    "lr": 3e-3,
    "epochs": 100,
    "warmup_epochs": 5,
    "min_lr": 1e-5,
    "effective_batch_size": 4096,
    "micro_batch_size": 256,
    "num_workers": 16,
    "weight_decay": 1e-1,
    "dropout": 0.1,
    "train_eval_samples": 10000,
}


class ImageNetDataset(Dataset):
    """Wraps an HF ImageNet split with an optional torchvision transform."""

    def __init__(self, dataset: HFDataset, transform: v2.Transform | None = None) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample = self.dataset[index]

        image = sample["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")  # Don't want RGBA

        label = sample["label"]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ViT on ImageNet-1k")

    # Model architecture (default=None: restored from checkpoint on --resume)
    p.add_argument("--num-encoders", type=int, default=None)
    p.add_argument("--embd-size", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--n-loops", type=int, default=None)
    p.add_argument("--loop-start", type=int, default=None)
    p.add_argument("--loop-end", type=int, default=None)

    # Training config (default=None: restored from checkpoint on --resume)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--warmup-epochs", type=int, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--effective-batch-size", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--train-eval-samples", type=int, default=None)

    p.add_argument("--resume", type=str, default=None,
                   help="Checkpoint path to resume from (opt-in)")
    p.add_argument("--name", type=str, default=None,
                   help="W&B run name; if omitted, wandb generates one")
    
    # Profiling-only modes: run one of these instead of training.
    p.add_argument("--benchmark-dataloader", action="store_true",
                   help="Benchmark training dataloader throughput, then exit")
    p.add_argument("--benchmark-rounds", type=int, default=5,
                   help="Rounds to average over (--benchmark-dataloader)")
    p.add_argument("--benchmark-num-batches", type=int, default=300, 
                   help="Batches timed per round (--benchmark-dataloader)")
    p.add_argument("--benchmark-warmup-batches", type=int, default=50,
                   help="Batches discarded per round (--benchmark-dataloader)")

    p.add_argument("--benchmark-gpu", action="store_true",
                   help="Benchmark GPU throughput on dummy data (no dataloader), then exit")
    p.add_argument("--gpu-benchmark-rounds", type=int, default=5,
                   help="Rounds to average over (--benchmark-gpu)")
    p.add_argument("--gpu-benchmark-num-batches", type=int, default=500,
                   help="Batches timed per round (--benchmark-gpu)")
    p.add_argument("--gpu-benchmark-warmup-batches", type=int, default=50,
                   help="Batches discarded per round (--benchmark-gpu)")

    p.add_argument("--profile-dataloader", action="store_true",
                   help="Profile per-batch retrieval and per-stage timings, then exit")
    p.add_argument("--profile-num-batches", type=int, default=1024,
                   help="Batches measured (--profile-dataloader)")
    p.add_argument("--profile-warmup-batches", type=int, default=50,
                   help="Batches discarded before measuring (--profile-dataloader)")
    p.add_argument("--profile-plot", action="store_true",
                   help="Show a histogram of batch retrieval times (--profile-dataloader)")
    # TODO: Show histogram of decode, rgb, and transform times as well
    
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    # On resume, fill any flag the user did not pass explicitly from the
    # run config stored in the checkpoint; fall back to DEFAULTS for the
    # rest (and for fresh runs). Explicitly passed flags always win.
    if args.resume is not None:
        stored_config = load_checkpoint_config(args.resume)
        if stored_config is not None:
            for key in DEFAULTS:
                if getattr(args, key) is None and key in stored_config:
                    setattr(args, key, stored_config[key])
        else:
            print(f"Warning: {args.resume} has no stored run config; "
                  "using defaults for omitted flags")
    for key, default in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, default)

    assert args.effective_batch_size % args.micro_batch_size == 0, \
        f"micro-batch size {args.micro_batch_size} must divide effective batch size {args.effective_batch_size}"
    grad_accum_steps = args.effective_batch_size // args.micro_batch_size
    
    mixup = v2.MixUp(alpha=1.0, num_classes=1000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")

    config = ViTConfig(
        n_heads=args.n_heads,
        embd_size=args.embd_size,
        patch_size=args.patch_size,
        dropout=args.dropout,
        num_encoders=args.num_encoders,
        input_shape=(224, 224, 3),
        output_size=1000,
        n_loops=args.n_loops,
        loop_start=args.loop_start,
        loop_end=args.loop_end
    )


    base_model = ViT(config).to(device)
    model: torch.nn.Module = torch.compile(base_model) if device == "cuda" else base_model

    optimizer = build_adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    training_config = TrainingConfig(
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        # Initialize later, and the gpu benchmark does not use the LR schedule.
        lr_scheduler_config={},
        mixup=mixup,
        grad_accum_steps=grad_accum_steps,
    )

    # GPU-only benchmark: no dataset is loaded, the model trains on dummy
    # data generated on the device. Build the model here (same config as
    # the training path below) and exit before load_dataset.
    if args.benchmark_gpu and (args.benchmark_dataloader or args.profile_dataloader):
        raise SystemExit("--benchmark-gpu is mutually exclusive with --benchmark-dataloader and --profile-dataloader")
    if args.benchmark_gpu:
        throughput = benchmark_gpu_throughput(
            model, training_config,
            batch_size=args.micro_batch_size,
            num_rounds=args.gpu_benchmark_rounds,
            warmup_batches=args.gpu_benchmark_warmup_batches,
            num_batches=args.gpu_benchmark_num_batches,
            autocast=(device == "cuda"),
        )
        print(f"GPU throughput: {throughput:.1f} img/s "
              f"(micro_batch_size={args.micro_batch_size}, "
              f"grad_accum_steps={grad_accum_steps}, "
              f"rounds={args.gpu_benchmark_rounds}, "
              f"batches/round={args.gpu_benchmark_num_batches}, "
              f"warmup={args.gpu_benchmark_warmup_batches}, "
              f"device={device})")
        return

    train_ds = load_dataset("ILSVRC/imagenet-1k", split="train")
    val_ds = load_dataset("ILSVRC/imagenet-1k", split="validation")

    num_train_samples = len(train_ds)
    num_val_samples = len(val_ds)

    eval_transform = v2.Compose([
        v2.ToImage(),
        # preserves aspect ratio, addresses varying image resolutions
        v2.Resize(size=256, interpolation=v2.InterpolationMode.BICUBIC),
        v2.CenterCrop(size=224),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_transform = v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(
            size=224,
            scale=(0.08, 1.0),
            ratio=(3 / 4, 4 / 3),
            interpolation=v2.InterpolationMode.BICUBIC,
        ),
        v2.RandomHorizontalFlip(p=0.5),
        # uint8 -> float32 conversion and normalization happen on the GPU
        # in train_model (see README: +68.6% dataloader throughput). 
    ])


    if args.benchmark_dataloader and args.profile_dataloader:
        raise SystemExit("--benchmark-dataloader and --profile-dataloader are mutually exclusive")
    if args.benchmark_dataloader or args.profile_dataloader:
        loader_kwargs = dict(
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True,
            in_order=False,
        )
        if args.benchmark_dataloader:
            throughput = benchmark_dataloader_throughput(
                train_ds, train_transform,
                batch_size=args.micro_batch_size,
                num_rounds=args.benchmark_rounds,
                warmup_batches=args.benchmark_warmup_batches,
                num_batches=args.benchmark_num_batches,
                **loader_kwargs,
            )
            print(f"Dataloader throughput: {throughput:.1f} img/s "
                  f"(micro_batch_size={args.micro_batch_size}, "
                  f"num_workers={args.num_workers}, "
                  f"rounds={args.benchmark_rounds}, "
                  f"batches/round={args.benchmark_num_batches}, "
                  f"warmup={args.benchmark_warmup_batches})")
        else:
            profile_dataloader(
                train_ds, train_transform,
                batch_size=args.micro_batch_size,
                num_batches=args.profile_num_batches,
                warmup_batches=args.profile_warmup_batches,
                plot=args.profile_plot,
                **loader_kwargs,
            )
        return

    clean_train_dataset = ImageNetDataset(train_ds, eval_transform)
    train_dataset = ImageNetDataset(train_ds, train_transform)
    val_dataset = ImageNetDataset(val_ds, eval_transform)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        in_order=False,
    )
    clean_train_dataloader = DataLoader(
        clean_train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=False,
        num_workers=args.num_workers // 2,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.micro_batch_size,
        shuffle=False,
        num_workers=args.num_workers // 2,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(num_train_samples / args.effective_batch_size)

    # TODO: Better implementation of lr_scheduler
    lr_scheduler_config = {
        "global_step": 1,
        "warmup_steps": args.warmup_epochs * steps_per_epoch,
        "total_steps": args.epochs * steps_per_epoch,
        "min_lr": args.min_lr,
        "max_lr": args.lr,
    }
    training_config.lr_scheduler_config = lr_scheduler_config

    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

    plot_metrics = {
        "train_losses": [], "val_losses": [],
        "train_accs": [], "val_accs": [],
        "train_epochs": [], "val_epochs": [],
    }

    if args.resume is not None:
        start_epoch, plot_metrics, wandb_run_id = resume_training_from_checkpoint(
            args.resume, model, optimizer, lr_scheduler_config, device=device
        )
    else:
        start_epoch, wandb_run_id = 0, None

    # Stored in checkpoints so --resume can restore omitted flags.
    run_config = {key: getattr(args, key) for key in DEFAULTS}

    wandb.init(
        project="imagenet-vit",
        name=args.name,
        id=wandb_run_id,
        resume="must" if wandb_run_id else None,
        config={
            # Model architecture
            "n_heads": config.n_heads,
            "embd_size": config.embd_size,
            "patch_size": config.patch_size,
            "num_encoders": config.num_encoders,
            "n_loops": args.n_loops,
            "loop_start": args.loop_start,
            "loop_end": args.loop_end,

            # Training config
            "epochs": args.epochs,
            "warmup_epochs": args.warmup_epochs,
            "batch_size": args.effective_batch_size,
            "micro_batch_size": args.micro_batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "dropout": config.dropout,
            "weight_decay": args.weight_decay,
        },
    )

    wandb.define_metric("epoch")
    wandb.define_metric("*", step_metric="epoch")
    wandb.define_metric("global_step", hidden=True)
    wandb.define_metric("lr", step_metric="global_step")


    for epoch in range(start_epoch, args.epochs):
        pbar = tqdm(total=num_train_samples, desc=f"Epoch: {epoch + 1}")
        start = time.perf_counter()
        train_model(model, train_dataloader, training_config, pbar, plot_metrics)

        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": plot_metrics["train_losses"][-1],
            "images per s": num_train_samples / elapsed,
        })

        if epoch == 0 or (epoch + 1) % 5 == 0:
            evaluate_train_and_val(
                model,
                clean_train_dataloader, val_dataloader,
                num_train_samples, num_val_samples,
                loss_fn, device, epoch,
                plot_metrics,
                train_eval_samples=args.train_eval_samples,
            )

            wandb.log({
                "train/accuracy": plot_metrics["train_accs"][-1],
                "val/loss": plot_metrics["val_losses"][-1],
                "val/accuracy": plot_metrics["val_accs"][-1],
            })

            print(f"Epoch: {epoch + 1} | "
                  f"train_loss: {plot_metrics['train_losses'][-1]:.4f} | "
                  f"train_acc: {plot_metrics['train_accs'][-1]:.2f} | "
                  f"val_loss: {plot_metrics['val_losses'][-1]:.4f} | "
                  f"val_acc: {plot_metrics['val_accs'][-1]:.2f}")

            save_checkpoint(
                epoch, model, 
                optimizer, lr_scheduler_config["global_step"], 
                plot_metrics, run_config
            )

    wandb.finish()


if __name__ == "__main__":
    main()
