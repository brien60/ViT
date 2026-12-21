"""Profiling utilities for the ViT training pipeline.

DataLoader throughput benchmarking and per-stage dataloader profiling,
condensed from commented-out blocks in imagenet.ipynb.
"""

import time

import numpy as np
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from datasets.arrow_dataset import Dataset as HFDataset
from torchvision.transforms import v2

import matplotlib.pyplot as plt


__all__ = [
    "TimingImageNetDataset",
    "benchmark_dataloader_throughput",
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

    for _ in range(num_rounds):
        loader_iter = iter(loader)

        for _ in range(warmup_batches):
            next(loader_iter)

        start = time.perf_counter()

        num_samples = 0
        for _ in range(num_batches):
            num_samples += len(next(loader_iter)[0])

        elapsed = time.perf_counter() - start
        times.append(num_samples / elapsed)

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

    for _ in range(warmup_batches):
        next(loader_iter)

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