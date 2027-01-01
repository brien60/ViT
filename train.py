import gc
from dataclasses import dataclass

from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torchvision.transforms import v2

import torch
import time

from tqdm import tqdm
from pathlib import Path

import math
import wandb



@dataclass
class TrainingConfig:
    """Stores the training-run settings consumed by `train_model`.

    Attributes:
        optimizer: Optimizer to use to update the model's parameters

        loss_fn: Loss function used to evaluate the model

        device: Device on which the model is stored

        lr_scheduler_config: Dictionary mapping the name of each lr scheduler configuration field to its value

        mixup: MixUp transformation to apply

        grad_accum_steps: Number of gradient accumulation steps to be performed with a micro-batch size of `train_DL.batch_size`

        mean: Per-channel mean used to normalize uint8 inputs on the GPU (ImageNet default)
        std: Per-channel standard deviation used to normalize uint8 inputs on the GPU (ImageNet default)
    """
    optimizer: Optimizer
    loss_fn: Module
    device: str
    lr_scheduler_config: dict[str, float | int]
    mixup: v2.Transform | None = None
    grad_accum_steps: int = 1
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_adamw(model: Module, lr: float, weight_decay: float) -> Optimizer:
    """Builds an AdamW optimizer that decays only 2D weights.

    Biases, LayerNorm parameters, and the positional/CLS embeddings
    (``E_pos``, ``CLS``) get ``weight_decay=0``; every other parameter
    (2D matrices such as conv/linear weights) gets ``weight_decay``.
    Previously a single ``AdamW(model.parameters(), weight_decay=...)``
    decayed everything, including norms and embeddings.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and name.rsplit(".", 1)[-1] not in ("E_pos", "CLS"):
            # account for torch.compile's "_orig_mod." prefix on param
            decay.append(param)
        else:
            no_decay.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def train_model(
        model: Module,
        train_DL: DataLoader,
        config: TrainingConfig,
        pbar: tqdm,
        plot_metrics: dict[str, list],
        autocast: bool = True
) -> None:
    """Trains the given model on one epoch of the given train dataloader, computing and recording the training loss.

    Can optionally apply MixUp on the training batches and/or use a learning rate scheduler

    Args:
        model: Model to train on

        train_DL: DataLoader containing the (possibly augmented) training batches

        config: TrainingConfig bundling the optimizer, loss function, device, lr scheduler configuration, MixUp transformation, and gradient accumulation steps

        pbar: Tqdm progress bar to update

        plot_metrics: Dictionary mapping the name of the metric to a list containing the metric's value for every previous epoch 

        autocast: Whether to use bf16 autocast mixed precision
    """

    assert config.grad_accum_steps >= 1, "grad_accum_steps must be greater than or equal to 1"
    train_loss = 0.0
    batch_group_samples = 0

    config.optimizer.zero_grad()
    model.train()

    mean = torch.tensor(config.mean, device=config.device).view(1, 3, 1, 1)
    std = torch.tensor(config.std, device=config.device).view(1, 3, 1, 1)

    for i, (x_train, y_train) in enumerate(train_DL):
        
        x_train = x_train.to(config.device, non_blocking=True)
        y_train = y_train.to(config.device, non_blocking=True)

        x_train = x_train.float().div_(255.0)
        x_train.sub_(mean).div_(std)

        if config.mixup is not None:
            x_train, y_train = config.mixup(x_train, y_train)

       
        batch_samples = len(x_train)

        with torch.autocast(config.device, torch.bfloat16, enabled=autocast):
            logits = model(x_train)
            loss = config.loss_fn(logits, y_train) * batch_samples

        train_loss += loss.detach()

        loss.backward()

        batch_group_samples += batch_samples

        if (i+1) % config.grad_accum_steps == 0 or i+1 == len(train_DL):
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(batch_group_samples)

            global_step = config.lr_scheduler_config["global_step"] # 1-indexed
            lr = get_lr_cosine_decay_with_warmup(config.lr_scheduler_config)

            for param_group in config.optimizer.param_groups:
                param_group["lr"] = lr

            if wandb.run is not None:
                wandb.log({
                    "global_step": global_step,
                    "lr": lr,
                })

            config.lr_scheduler_config["global_step"] += 1

            config.optimizer.step()
            config.optimizer.zero_grad()
            
            batch_group_samples = 0


        # if i == 0:
            # gc.collect()
            # gc.freeze()
            # gc.disable()
        # elif (i + 1) % 5000 == 0:
            # gc.collect()

        pbar.update(len(x_train))

        

    pbar.close()

    # if scheduler is not None:
    #     scheduler.step()

    plot_metrics["train_losses"].append(train_loss.item() / len(train_DL.dataset))
    plot_metrics["train_epochs"].append(len(plot_metrics["train_epochs"]) + 1)




def load_checkpoint_config(
        checkpoint_path: str | Path,
) -> dict | None:
    """Returns the run configuration stored in a checkpoint, if any.

    `save_checkpoint` stores the hyperparameters under the ``"config"`` key
    when given a `run_config`. Checkpoints saved before that change have no
    ``"config"`` key and this returns None, in which case callers fall back
    to defaults / explicitly passed flags.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    config = checkpoint.get("config")
    if config is not None and not isinstance(config, dict):
        raise TypeError(
            f"checkpoint {checkpoint_path} has a non-dict 'config' entry: {type(config)}"
        )
    return config


def save_checkpoint(
        epoch: int,
        model: Module,
        optimizer: Optimizer,
        # scheduler: LRScheduler,
        global_step: int,
        plot_metrics: dict[str, list],
        run_config: dict | None = None,
) -> None:
    """Saves the current state of the model, optimizer, scheduler, and plot metrics in a .pt file

    Args:
        Use base model to avoid weird torch.compile stuff

        run_config: Hyperparameters needed to resume the run (e.g. lr,
            epochs, batch sizes, architecture). Stored under ``"config"``
            so `train_imagenet.py --resume` can restore flags the user
            does not pass explicitly. Omitted when None.
    """
    checkpoint_path = Path(f"checkpoints/imagenet_vit_{epoch+1}.pt")
    checkpoint_path.parent.mkdir(exist_ok=True)

    checkpoint = {
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        # "scheduler": scheduler.state_dict(),
        "global_step": global_step,
        "plot_metrics": plot_metrics,
        "wandb_run_id": wandb.run.id,
    }
    if run_config is not None:
        checkpoint["config"] = run_config

    torch.save(checkpoint, checkpoint_path)


def resume_training_from_checkpoint(
        checkpoint_path: str | Path,
        model: Module,
        optimizer: Optimizer,
        lr_scheduler_config: dict[str, float | int],
        device: str | None = None,
) -> tuple[int, dict[str, list], str]:
    """Restores training state from a checkpoint saved by `save_checkpoint`.

    Loads the model and optimizer state in-place and updates `global_step` in
    `lr_scheduler_config` in-place, so training can continue from the next epoch.

    Args:
        checkpoint_path: Path to the .pt checkpoint file

        model: Model to load the checkpoint's weights into

        optimizer: Optimizer to load the checkpoint's state into

        lr_scheduler_config: Dictionary whose "global_step" is set to the checkpoint's step

        device: Optional device to load the checkpoint's tensors onto

    Returns:
        Tuple of (start_epoch, plot_metrics, wandb_run_id), where start_epoch is
        the next 0-indexed epoch to run. `save_checkpoint` stores `epoch + 1`
        (the epoch just finished, 1-indexed), so this is that stored value and
        `range(start_epoch, epochs)` resumes with the following epoch.
        plot_metrics are the restored metric lists, and wandb_run_id is the
        id of the original wandb run to resume
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    required = ("epoch", "model", "optimizer", "global_step", "plot_metrics", "wandb_run_id")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(
            f"checkpoint {checkpoint_path} is missing keys {missing}; "
            f"expected a checkpoint saved by `save_checkpoint`"
        )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    lr_scheduler_config["global_step"] = checkpoint["global_step"]

    return checkpoint["epoch"], checkpoint["plot_metrics"], checkpoint["wandb_run_id"]


def get_lr_cosine_decay_with_warmup(
        config: dict[str, int | float]
    ):
    step = config["global_step"]

    if step < config["warmup_steps"]:
        return config["max_lr"] * (step / config["warmup_steps"])

    progress = (step - config["warmup_steps"]) / (config["total_steps"] - config["warmup_steps"])

    cosine = 0.5 * (1 + math.cos(math.pi * progress))

    return config["min_lr"] + (config["max_lr"] - config["min_lr"]) * cosine

# TODO: better way to choose which scheduler
def get_lr_double_cosine_decay_with_warmup(
        config: dict[str, int | float]
    ):
    step = config["global_step"]

    if step < config["warmup_steps"]:
        return config["max_lr_first_decay"] * (step / config["warmup_steps"])

    elif step < config["first_decay_steps"]:
        progress = (step - config["warmup_steps"]) / (config["first_decay_steps"] - config["warmup_steps"])
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return config["min_lr_first_decay"] + (config["max_lr_first_decay"] - config["min_lr_first_decay"]) * cosine


    progress = (step - config["first_decay_steps"]) / (config["total_steps"] - config["first_decay_steps"])
    cosine = 0.5 * (1 + math.cos(math.pi * progress))

    return config["min_lr_second_decay"] + (config["min_lr_first_decay"] - config["min_lr_second_decay"]) * cosine

