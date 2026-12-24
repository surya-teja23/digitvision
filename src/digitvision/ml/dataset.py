"""MNIST dataset preparation and DataLoader utilities."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets
from torchvision.transforms import InterpolationMode, v2

from digitvision.ml.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PIN_MEMORY,
    DEFAULT_SEED,
    DEFAULT_TRAIN_RATIO,
    AugmentationConfig,
)
from digitvision.ml.preprocess import create_transform


@dataclass(frozen=True, slots=True)
class NormalizationStats:
    """Pixel normalization statistics calculated from training samples."""

    mean: float
    std: float


@dataclass(frozen=True, slots=True)
class MNISTDatasets:
    """Prepared MNIST datasets and their normalization statistics."""

    train: Subset
    val: Subset
    test: datasets.MNIST
    stats: NormalizationStats


@dataclass(frozen=True, slots=True)
class MNISTDataLoaders:
    """DataLoaders for training, validation and testing."""

    train: DataLoader
    val: DataLoader
    test: DataLoader


def calculate_normalization_stats(
    dataset: datasets.MNIST,
    indices: list[int],
) -> NormalizationStats:
    """Calculate pixel statistics using only selected training samples.

    Pixel intensities are scaled from [0, 255] to [0, 1] before
    calculating the population mean and standard deviation.

    Args:
        dataset: Raw MNIST dataset.
        indices: Indices belonging to the training split.

    Returns:
        Training-split normalization statistics.
    """
    if not indices:
        raise ValueError("Training indices must not be empty.")

    pixels = dataset.data[indices].to(torch.float32) / 255.0

    mean = float(pixels.mean().item())
    std = float(pixels.std(correction=0).item())

    return NormalizationStats(mean=mean, std=std)


def create_augmentations(
    config: AugmentationConfig | None = None,
) -> list[nn.Module]:
    """Construct augmentation operations from a configuration.

    Args:
        config: Optional training augmentation configuration.

    Returns:
        List of augmentation transformations.

    Raises:
        ValueError: If an unsupported augmentation is specified.
    """
    if config is None:
        return []

    augmentations: list[nn.Module] = []

    for name in config:
        if name != "RandomAffine":
            raise ValueError(f"Unsupported augmentation: {name!r}.")

    if "RandomAffine" in config:
        params = config["RandomAffine"]

        degrees = params["degrees"]

        if isinstance(degrees, (int, float)):
            if degrees < 0:
                raise ValueError("Scalar degrees must be non-negative.")

            degrees = (-float(degrees), float(degrees))

        shear = params.get("shear")

        if isinstance(shear, (int, float)):
            if shear < 0:
                raise ValueError("Scalar shear must be non-negative.")

            shear = (-float(shear), float(shear))

        augmentations.append(
            v2.RandomAffine(
                degrees=degrees,
                translate=params.get("translate"),
                scale=params.get("scale"),
                shear=shear,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        )

    return augmentations


def create_datasets(
    data_dir: str | Path,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SEED,
    augmentation_config: AugmentationConfig | None = None,
    download: bool = False,
) -> MNISTDatasets:
    """Load MNIST and construct reproducible dataset splits.

    Training and validation samples are drawn from the official
    MNIST training dataset. The official test dataset is preserved.

    Normalization statistics are calculated exclusively from the
    training split. Augmentation is applied only during training.

    Args:
        data_dir: Root directory containing the MNIST dataset.
        train_ratio: Fraction of official training samples used
            for training.
        seed: Random seed used for dataset splitting.
        augmentation_config: Optional training augmentation settings.
        download: Whether to download missing MNIST files.

    Returns:
        Prepared training, validation and test datasets together
        with training-split normalization statistics.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")

    data_dir = Path(data_dir)

    # Load the official training dataset without transformations.
    raw_train = datasets.MNIST(
        root=data_dir,
        train=True,
        download=download,
    )

    train_size = int(len(raw_train) * train_ratio)
    val_size = len(raw_train) - train_size

    if train_size == 0 or val_size == 0:
        raise ValueError("Training and validation splits must not be empty.")

    # Create reproducible training and validation indices.
    split_generator = torch.Generator().manual_seed(seed)

    train_split, val_split = random_split(
        raw_train,
        [train_size, val_size],
        generator=split_generator,
    )

    train_indices = list(train_split.indices)
    val_indices = list(val_split.indices)

    # Calculate normalization statistics from training samples only.
    stats = calculate_normalization_stats(
        raw_train,
        train_indices,
    )

    # Construct separate training and evaluation transformations.
    augmentations = create_augmentations(augmentation_config)

    train_transform = create_transform(
        mean=stats.mean,
        std=stats.std,
        augmentations=augmentations,
    )

    eval_transform = create_transform(
        mean=stats.mean,
        std=stats.std,
    )

    # Use separate dataset instances to prevent transform sharing.
    raw_train.transform = train_transform

    full_val_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        transform=eval_transform,
        download=False,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        transform=eval_transform,
        download=download,
    )

    train_dataset = Subset(
        raw_train,
        train_indices,
    )

    val_dataset = Subset(
        full_val_dataset,
        val_indices,
    )

    return MNISTDatasets(
        train=train_dataset,
        val=val_dataset,
        test=test_dataset,
        stats=stats,
    )


def create_dataloaders(
    prepared_datasets: MNISTDatasets,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    num_workers: int = DEFAULT_NUM_WORKERS,
    pin_memory: bool = DEFAULT_PIN_MEMORY,
) -> MNISTDataLoaders:
    """Create DataLoaders for prepared MNIST datasets.

    Only the training DataLoader shuffles its samples.

    Args:
        prepared_datasets: Prepared MNIST dataset splits.
        batch_size: Number of samples per batch.
        seed: Random seed controlling training sample shuffling.
        num_workers: Number of worker processes for data loading.
        pin_memory: Whether to use pinned host memory.

    Returns:
        Training, validation and test DataLoaders.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")

    train_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        prepared_datasets.train,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        prepared_datasets.val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        prepared_datasets.test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return MNISTDataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
    )


def create_test_dataloader(
    data_dir: str | Path,
    stats: NormalizationStats,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    pin_memory: bool = DEFAULT_PIN_MEMORY,
    download: bool = False,
) -> DataLoader:
    """Create a standalone DataLoader for the official MNIST test set.

    Normalization statistics must come from the trained model's
    preprocessing configuration.

    Args:
        data_dir: Root directory containing the MNIST dataset.
        stats: Normalization statistics from the trained model.
        batch_size: Number of samples per batch.
        num_workers: Number of worker processes for data loading.
        pin_memory: Whether to use pinned host memory.
        download: Whether to download missing MNIST files.

    Returns:
        DataLoader for the official MNIST test dataset.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")

    transform = create_transform(
        mean=stats.mean,
        std=stats.std,
    )

    test_dataset = datasets.MNIST(
        root=Path(data_dir),
        train=False,
        transform=transform,
        download=download,
    )

    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
