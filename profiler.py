"""Profiling utilities for the ViT training pipeline.

DataLoader throughput benchmarking, per-stage dataloader profiling, and
GPU-only throughput benchmarking on dummy data.
"""

import time

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader, Dataset
from datasets.arrow_dataset import Dataset as HFDataset
from torchvision.transforms import v2

from train import TrainingConfig
from tqdm import tqdm

import matplotlib.pyplot as plt


__all__ = [
    "TimingImageNetDataset",
    "benchmark_dataloader_throughput",
    "benchmark_gpu_throughput",
    "profile_dataloader",
]


class TimingImageNetDataset(Dataset):
    """Timing-enabled counterpart of the training ImageNetDataset.

    Mirrors ImageNetDataset's `__getitem__` (HF dataset access, RGB conversion,
    transform) and times each stage, returning
    `(image, label, t_decode, t_rgb, t_transform)` in seconds. Training uses
    ImageNetDataset; this class exists only for profiling.
    """

    def __init__(self, dataset: HFDataset, transform: v2.Transform | None = None) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, int, float, float, float]:
        t0 = time.perf_counter()
        sample = self.dataset[index]
        t1 = time.perf_counter()

        image = sample["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")  # Don't want RGBA

        label = sample["label"]
        t2 = time.perf_counter()

        if self.transform is not None:
            image = self.transform(image)
        t3 = time.perf_counter()

        return image, label, t1 - t0, t2 - t1, t3 - t2


def _check_batch_budget(loader: DataLoader, warmup_batches: int, num_batches: int) -> None:
    """Reject warmup + measured batches that would run past one epoch of `loader`.

    `iter(loader)` raises StopIteration once an epoch is exhausted, so requesting
    more batches than `len(loader)` crashes with a bare StopIteration. Fail
    early with the actual batch count instead.
    """
    if warmup_batches < 0 or num_batches < 1:
        raise ValueError(
            f"warmup_batches must be >= 0 and num_batches >= 1, "
            f"got warmup_batches={warmup_batches}, num_batches={num_batches}"
        )
    if warmup_batches + num_batches > len(loader):
        raise ValueError(
            f"warmup_batches + num_batches = {warmup_batches + num_batches} exceeds "
            f"one epoch of the loader ({len(loader)} batches); "
            f"reduce the counts or increase the dataset / batch size"
        )


def _require_transform(transform: v2.Transform | None, fn_name: str) -> None:
    if transform is None:
        raise ValueError(
            f"{fn_name} requires a transform: without one __getitem__ returns a PIL "
            f"image, which the DataLoader's default collate_fn cannot batch"
        )


def benchmark_dataloader_throughput(
        dataset: HFDataset,
        transform: v2.Transform | None,
        batch_size: int,
        num_rounds: int = 5,
        warmup_batches: int = 50,
        num_batches: int = 300,
        **loader_kwargs,
) -> float:
    """Measures the sustained throughput of a profiling DataLoader in images per second.

    Constructs a DataLoader over a TimingImageNetDataset view of `dataset` with
    the given batch size and loader settings. Each round creates a fresh
    iterator, discards `warmup_batches` batches so the workers fill their
    prefetch queues, then times `num_batches` consecutive retrievals.
    
    Shows a tqdm progress bar over all batches (warmup included) across rounds.

    Args:
        dataset: Raw dataset to wrap for profiling

        transform: Transform to apply to each sample

        batch_size: Batch size for the constructed DataLoader

        num_rounds: Number of measurement rounds to average over

        warmup_batches: Number of batches discarded per round before timing

        num_batches: Number of batches timed per round

        loader_kwargs: Extra keyword arguments for the constructed DataLoader
            (e.g. num_workers, shuffle, pin_memory, persistent_workers)

    Returns:
        Mean throughput in images per second across rounds
    """
    loader = DataLoader(
        TimingImageNetDataset(dataset, transform),
        batch_size=batch_size,
        **loader_kwargs,
    )

    _require_transform(transform, "benchmark_dataloader_throughput")
    if num_rounds < 1 or batch_size < 1:
        raise ValueError(
            f"num_rounds and batch_size must be >= 1, got num_rounds={num_rounds}, batch_size={batch_size}"
        )
    _check_batch_budget(loader, warmup_batches, num_batches)

    times = []

    pbar = tqdm(
        total=num_rounds * (warmup_batches + num_batches),
        desc="Dataloader benchmark",
    )

    for _ in range(num_rounds):
        loader_iter = iter(loader)

        for _ in range(warmup_batches):
            next(loader_iter)
            pbar.update(1)

        start = time.perf_counter()

        num_samples = 0
        for _ in range(num_batches):
            num_samples += len(next(loader_iter)[0])
            pbar.update(1)

        elapsed = time.perf_counter() - start
        times.append(num_samples / elapsed)

    pbar.close()

    return float(np.mean(times))


def benchmark_gpu_throughput(
        model: Module,
        config: TrainingConfig,
        batch_size: int,
        num_classes: int = 1000,
        input_size: tuple[int, int] = (224, 224),
        num_rounds: int = 5,
        warmup_batches: int = 50,
        num_batches: int = 500,
        autocast: bool = True,
) -> float:
    """Measures the sustained training throughput of `model` on dummy data.

    Unlike `benchmark_dataloader_throughput`, no DataLoader is involved: a
    single dummy batch of uniform random float32 inputs and random labels
    is generated on `config.device` once and reused (cloned, then scaled /
    normalized exactly as `train_model` does), so the measurement isolates
    the device's forward + backward + optimizer-step cost from data loading
    and host-to-device transfers. 
    
    The step mirrors `train_model`: MixUp is applied when `config.mixup` is set, 
    and gradients accumulate over `config.grad_accum_steps` batches, scaled by 
    the number of samples in the group before each optimizer step.
    
    Shows a tqdm progress bar overall batches (warmup included) across rounds.

    Args:
        model: Model to train on dummy data

        config: TrainingConfig bundling the optimizer, loss function,
            device, MixUp transformation, gradient accumulation steps, and
            normalization mean/std. `lr_scheduler_config` is unused.

        batch_size: Number of dummy images per step (micro-batch size)

        num_classes: Number of classes dummy labels are drawn from

        input_size: (height, width) of each dummy image

        num_rounds: Number of measurement rounds to average over

        warmup_batches: Number of untimed steps discarded per round

        num_batches: Number of steps timed per round

        autocast: Whether to use bf16 autocast mixed precision

    Returns:
        Mean throughput in images per second across rounds
    """
    if batch_size < 1 or num_classes < 2 or config.grad_accum_steps < 1:
        raise ValueError(
            f"batch_size, num_classes, and grad_accum_steps must be >= 1, 2, 1 "
            f"respectively, got batch_size={batch_size}, num_classes={num_classes}, "
            f"grad_accum_steps={config.grad_accum_steps}"
        )
    if num_rounds < 1 or num_batches < 1 or warmup_batches < 0:
        raise ValueError(
            f"num_rounds and num_batches must be >= 1 and warmup_batches >= 0, "
            f"got num_rounds={num_rounds}, num_batches={num_batches}, "
            f"warmup_batches={warmup_batches}"
        )

    model.train()

    mean = torch.tensor(config.mean, device=config.device).view(1, 3, 1, 1)
    std = torch.tensor(config.std, device=config.device).view(1, 3, 1, 1)

    # Generated once and reused (cloned before normalization so the
    # in-place scaling does not corrupt the next batch).
    dummy_x = torch.rand(
        batch_size, 3, *input_size,
        device=config.device, dtype=torch.float32,
    )
    dummy_y = torch.randint(
        low=0, high=num_classes, size=(batch_size,),
        device=config.device, dtype=torch.long,
    )

    def run_phase(n_batches: int, pbar: tqdm) -> None:
        batch_group_samples = 0

        for i in range(n_batches):
            x = dummy_x.clone()
            x.div_(255.0).sub_(mean).div_(std)

            y = dummy_y
            if config.mixup is not None:
                x, y = config.mixup(x, y)
            batch_samples = len(x)

            with torch.autocast(config.device, torch.bfloat16, enabled=autocast):
                logits = model(x)
                loss = config.loss_fn(logits, y) * batch_samples

            loss.backward()
            batch_group_samples += batch_samples

            if (i + 1) % config.grad_accum_steps == 0 or i + 1 == n_batches:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(batch_group_samples)

                config.optimizer.step()
                config.optimizer.zero_grad()
                batch_group_samples = 0

            pbar.update(1)

    times = []

    pbar = tqdm(
        total=num_rounds * (warmup_batches + num_batches),
        desc="GPU benchmark",
    )

    for _ in range(num_rounds):
        config.optimizer.zero_grad()
        run_phase(warmup_batches, pbar)

        if config.device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        run_phase(num_batches, pbar)

        if config.device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        times.append(num_batches * batch_size / elapsed)

    pbar.close()

    return float(np.mean(times))




def _print_time_stats(times: list[float], label: str) -> None:
    """Prints the mean, 95th/99th percentiles, and max of `times` in milliseconds.

    Args:
        times: List of durations in seconds

        label: Description printed alongside the statistics
    """
    arr = np.asarray(times) * 1000

    if arr.size == 0:
        raise ValueError(f"no timings recorded for {label!r}; check num_batches / warmup_batches")

    print(
        f"{label}: "
        f"mean {arr.mean():.2f} ms | "
        f"95th percentile: {np.percentile(arr, 95):.2f} ms | "
        f"99th percentile: {np.percentile(arr, 99):.2f} ms | "
        f"max: {arr.max():.2f} ms"
    )


def profile_dataloader(
        dataset: HFDataset,
        transform: v2.Transform | None,
        batch_size: int,
        num_batches: int = 512,
        warmup_batches: int = 50,
        plot: bool = True,
        **loader_kwargs,
) -> dict[str, list[float]]:
    """Profiles per-batch retrieval latency of a DataLoader and prints a summary.

    Constructs a DataLoader over a TimingImageNetDataset view of `dataset` with
    the given batch size and loader settings, discards `warmup_batches`
    batches, then measures the wall-clock time to retrieve each of the next
    `num_batches` batches, alongside the per-image stage timings (decode, rgb
    conversion, transform) the dataset records.
    
    Shows a tqdm progress bar over all batches (warmup included).

    Args:
        dataset: Raw dataset to wrap for profiling

        transform: Transform to apply to each sample

        batch_size: Batch size for the constructed DataLoader

        num_batches: Number of batches to measure

        warmup_batches: Number of batches discarded before measuring

        plot: Whether to plot a histogram of the batch retrieval times

        loader_kwargs: Extra keyword arguments for the constructed DataLoader
            (e.g. num_workers, shuffle, pin_memory, persistent_workers)

    Returns:
        Dictionary mapping each measured quantity ("batch_retrieval", "decode",
        "rgb_conversion", "transform") to its list of times in seconds
    """
    loader = DataLoader(
        TimingImageNetDataset(dataset, transform),
        batch_size=batch_size,
        **loader_kwargs,
    )

    _require_transform(transform, "profile_dataloader")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    _check_batch_budget(loader, warmup_batches, num_batches)

    loader_iter = iter(loader)

    pbar = tqdm(
        total=warmup_batches + num_batches,
        desc="Profiling dataloader",
    )

    for _ in range(warmup_batches):
        next(loader_iter)
        pbar.update(1)

    data_wait_times: list[float] = []
    decode_times: list[float] = []
    rgb_times: list[float] = []
    transform_times: list[float] = []

    for _ in range(num_batches):
        start = time.perf_counter()

        _, _, t_decode, t_rgb, t_transform = next(loader_iter)

        elapsed = time.perf_counter() - start
        data_wait_times.append(elapsed)

        decode_times.extend(t_decode.tolist())
        rgb_times.extend(t_rgb.tolist())
        transform_times.extend(t_transform.tolist())

        pbar.update(1)

    pbar.close()

    _print_time_stats(data_wait_times, "Mean batch retrieval time")
    _print_time_stats(decode_times, "Mean decoding time / img")
    _print_time_stats(rgb_times, "Mean rgb conversion time / img")
    _print_time_stats(transform_times, "Mean transform time / img")

    if plot:
        plt.figure(figsize=(10, 5))
        plt.hist(np.asarray(data_wait_times) * 1000, bins=50)
        plt.xlabel("Batch retrieval time (ms)")
        plt.ylabel("Frequency")
        plt.title("DataLoader Retrieval Time Distribution")
        plt.show()

    return {
        "batch_retrieval": data_wait_times,
        "decode": decode_times,
        "rgb_conversion": rgb_times,
        "transform": transform_times,
    }