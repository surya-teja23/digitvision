"""Tests for DigitVision dataset preparation and DataLoaders."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torchvision import datasets
from torchvision.transforms import v2

from digitvision.ml.config import (
    DEFAULT_SEED,
    IMAGE_SIZE,
    INPUT_SHAPE,
    NUM_CLASSES,
    AugmentationConfig,
    default_augmentation_config,
)
from digitvision.ml.dataset import (
    MNISTDatasets,
    NormalizationStats,
    calculate_normalization_stats,
    create_augmentations,
    create_dataloaders,
    create_datasets,
    create_test_dataloader,
)


class FakeMNIST(datasets.MNIST):
    """Synthetic MNIST dataset without file loading or downloading."""

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        download: bool = False,
    ) -> None:
        self.root = str(root)
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download_requested = download

        sample_count = 100 if train else 20
        seed = DEFAULT_SEED if train else DEFAULT_SEED + 1

        generator = torch.Generator().manual_seed(seed)

        self.data = torch.randint(
            low=0,
            high=256,
            size=(sample_count, IMAGE_SIZE, IMAGE_SIZE),
            dtype=torch.uint8,
            generator=generator,
        )

        self.targets = torch.arange(sample_count, dtype=torch.long) % NUM_CLASSES


@pytest.fixture
def mock_mnist(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace real MNIST loading with synthetic data."""
    monkeypatch.setattr(datasets, "MNIST", FakeMNIST)


@pytest.fixture
def prepared_datasets(
    mock_mnist: None,
    tmp_path: Path,
) -> MNISTDatasets:
    """Create synthetic training, validation and test datasets."""
    return create_datasets(
        data_dir=tmp_path,
        train_ratio=0.8,
        seed=DEFAULT_SEED,
        download=False,
    )


# Normalization statistics


def test_calculate_normalization_stats(
    tmp_path: Path,
) -> None:
    """Calculate statistics from known pixel values."""
    dataset = FakeMNIST(root=tmp_path)

    dataset.data = torch.stack(
        [
            torch.zeros(
                (IMAGE_SIZE, IMAGE_SIZE),
                dtype=torch.uint8,
            ),
            torch.full(
                (IMAGE_SIZE, IMAGE_SIZE),
                255,
                dtype=torch.uint8,
            ),
        ]
    )

    stats = calculate_normalization_stats(
        dataset,
        indices=[0, 1],
    )

    assert stats.mean == pytest.approx(0.5)
    assert stats.std == pytest.approx(0.5)


def test_normalization_stats_use_selected_indices(
    tmp_path: Path,
) -> None:
    """Exclude samples outside the selected training indices."""
    dataset = FakeMNIST(root=tmp_path)

    dataset.data = torch.stack(
        [
            torch.zeros(
                (IMAGE_SIZE, IMAGE_SIZE),
                dtype=torch.uint8,
            ),
            torch.full(
                (IMAGE_SIZE, IMAGE_SIZE),
                255,
                dtype=torch.uint8,
            ),
            torch.full(
                (IMAGE_SIZE, IMAGE_SIZE),
                255,
                dtype=torch.uint8,
            ),
        ]
    )

    stats = calculate_normalization_stats(
        dataset,
        indices=[0, 1],
    )

    assert stats.mean == pytest.approx(0.5)
    assert stats.std == pytest.approx(0.5)


def test_normalization_stats_reject_empty_indices(
    tmp_path: Path,
) -> None:
    """Reject empty training indices."""
    dataset = FakeMNIST(root=tmp_path)

    with pytest.raises(ValueError, match="indices"):
        calculate_normalization_stats(
            dataset,
            indices=[],
        )


# Data augmentation


@pytest.mark.parametrize("config", [None, {}])
def test_create_augmentations_disabled(
    config: AugmentationConfig | None,
) -> None:
    """Return no augmentations when augmentation is disabled."""
    assert create_augmentations(config) == []


def test_create_default_augmentations() -> None:
    """Create the configured RandomAffine transformation."""
    augmentations = create_augmentations(
        default_augmentation_config(),
    )

    assert len(augmentations) == 1

    affine = augmentations[0]

    assert isinstance(affine, v2.RandomAffine)
    assert list(affine.degrees) == [-10.0, 10.0]
    assert affine.translate == pytest.approx((0.1, 0.1))
    assert affine.scale == pytest.approx((0.9, 1.1))
    assert affine.shear == pytest.approx((-5.0, 5.0))


def test_create_random_affine_degree_range() -> None:
    """Support explicitly configured rotation ranges."""
    config: AugmentationConfig = {
        "RandomAffine": {
            "degrees": (-5.0, 15.0),
        }
    }

    augmentations = create_augmentations(config)

    affine = augmentations[0]

    assert isinstance(affine, v2.RandomAffine)
    assert list(affine.degrees) == [-5.0, 15.0]


def test_create_augmentations_rejects_negative_degrees() -> None:
    """Reject negative scalar rotation limits."""
    config: AugmentationConfig = {
        "RandomAffine": {
            "degrees": -10,
        }
    }

    with pytest.raises(ValueError, match="degrees"):
        create_augmentations(config)


def test_create_augmentations_rejects_negative_shear() -> None:
    """Reject negative scalar shear limits."""
    config: AugmentationConfig = {
        "RandomAffine": {
            "degrees": 10,
            "shear": -5,
        }
    }

    with pytest.raises(ValueError, match="shear"):
        create_augmentations(config)


def test_augmentation_preserves_image_shape() -> None:
    """Preserve image dimensions and data type."""
    augmentations = create_augmentations(
        default_augmentation_config(),
    )

    image = torch.ones(INPUT_SHAPE)

    with torch.random.fork_rng(devices=[]):
        result = augmentations[0](image)

    assert result.shape == INPUT_SHAPE
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all().item()


# Dataset preparation


def test_create_datasets_split_sizes(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Verify the default training and validation split."""
    assert len(prepared_datasets.train) == 80
    assert len(prepared_datasets.val) == 20
    assert len(prepared_datasets.test) == 20


def test_dataset_split_indices(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Ensure splits are disjoint and cover all training samples."""
    train_indices = set(prepared_datasets.train.indices)
    val_indices = set(prepared_datasets.val.indices)

    assert train_indices.isdisjoint(val_indices)
    assert train_indices | val_indices == set(range(100))


def test_dataset_split_is_reproducible(
    mock_mnist: None,
    tmp_path: Path,
) -> None:
    """Produce identical splits when using the same seed."""
    first = create_datasets(
        data_dir=tmp_path,
        seed=42,
    )

    second = create_datasets(
        data_dir=tmp_path,
        seed=42,
    )

    assert first.train.indices == second.train.indices
    assert first.val.indices == second.val.indices

    assert first.stats.mean == pytest.approx(second.stats.mean)
    assert first.stats.std == pytest.approx(second.stats.std)


def test_different_seeds_produce_different_splits(
    mock_mnist: None,
    tmp_path: Path,
) -> None:
    """Change sample selection when the seed changes."""
    first = create_datasets(
        data_dir=tmp_path,
        seed=42,
    )

    second = create_datasets(
        data_dir=tmp_path,
        seed=123,
    )

    assert set(first.train.indices) != set(second.train.indices)


@pytest.mark.parametrize(
    ("train_ratio", "train_size", "val_size"),
    [
        (0.5, 50, 50),
        (0.7, 70, 30),
        (0.8, 80, 20),
        (0.9, 90, 10),
    ],
)
def test_custom_dataset_split_ratios(
    mock_mnist: None,
    tmp_path: Path,
    train_ratio: float,
    train_size: int,
    val_size: int,
) -> None:
    """Support configurable training and validation proportions."""
    prepared = create_datasets(
        data_dir=tmp_path,
        train_ratio=train_ratio,
    )

    assert len(prepared.train) == train_size
    assert len(prepared.val) == val_size


@pytest.mark.parametrize(
    "train_ratio",
    [0.0, 1.0, -0.1, 1.1, float("nan")],
)
def test_create_datasets_rejects_invalid_ratio(
    mock_mnist: None,
    tmp_path: Path,
    train_ratio: float,
) -> None:
    """Reject invalid training ratios."""
    with pytest.raises(ValueError, match="train_ratio"):
        create_datasets(
            data_dir=tmp_path,
            train_ratio=train_ratio,
        )


def test_create_datasets_rejects_empty_split(
    mock_mnist: None,
    tmp_path: Path,
) -> None:
    """Reject ratios that produce an empty training split."""
    with pytest.raises(ValueError, match="empty"):
        create_datasets(
            data_dir=tmp_path,
            train_ratio=0.001,
        )


def test_dataset_statistics_use_training_split(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Calculate normalization statistics from training samples only."""
    dataset = prepared_datasets.train.dataset

    assert isinstance(dataset, FakeMNIST)

    indices = list(prepared_datasets.train.indices)

    pixels = dataset.data[indices].numpy()
    pixels = pixels.astype(np.float64) / 255.0

    expected_mean = float(pixels.mean())
    expected_std = float(pixels.std())

    assert prepared_datasets.stats.mean == pytest.approx(
        expected_mean,
        abs=1e-6,
    )

    assert prepared_datasets.stats.std == pytest.approx(
        expected_std,
        abs=1e-6,
    )


def test_dataset_sample_shape(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Verify transformed samples across all dataset splits."""
    for dataset in (
        prepared_datasets.train,
        prepared_datasets.val,
        prepared_datasets.test,
    ):
        image, label = dataset[0]

        assert isinstance(image, torch.Tensor)
        assert image.shape == INPUT_SHAPE
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all().item()

        assert isinstance(label, int)
        assert 0 <= label < NUM_CLASSES


def test_training_and_validation_use_separate_datasets(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Prevent training transformations from affecting validation."""
    assert prepared_datasets.train.dataset is not prepared_datasets.val.dataset


def test_augmentation_applies_only_to_training(
    mock_mnist: None,
    tmp_path: Path,
) -> None:
    """Exclude random augmentation from validation and testing."""
    prepared = create_datasets(
        data_dir=tmp_path,
        augmentation_config=default_augmentation_config(),
    )

    train_dataset = prepared.train.dataset
    val_dataset = prepared.val.dataset
    test_dataset = prepared.test

    assert isinstance(train_dataset, FakeMNIST)
    assert isinstance(val_dataset, FakeMNIST)

    train_transform = train_dataset.transform
    val_transform = val_dataset.transform
    test_transform = test_dataset.transform

    assert isinstance(train_transform, v2.Compose)
    assert isinstance(val_transform, v2.Compose)
    assert isinstance(test_transform, v2.Compose)

    assert any(
        isinstance(transform, v2.RandomAffine)
        for transform in train_transform.transforms
    )

    assert not any(
        isinstance(transform, v2.RandomAffine) for transform in val_transform.transforms
    )

    assert not any(
        isinstance(transform, v2.RandomAffine)
        for transform in test_transform.transforms
    )


def test_all_splits_use_training_normalization(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Apply identical normalization statistics to every split."""
    train_dataset = prepared_datasets.train.dataset
    val_dataset = prepared_datasets.val.dataset

    assert isinstance(train_dataset, FakeMNIST)
    assert isinstance(val_dataset, FakeMNIST)

    mean = prepared_datasets.stats.mean
    std = prepared_datasets.stats.std

    samples = (
        (
            prepared_datasets.train,
            train_dataset.data[prepared_datasets.train.indices[0]],
        ),
        (
            prepared_datasets.val,
            val_dataset.data[prepared_datasets.val.indices[0]],
        ),
        (
            prepared_datasets.test,
            prepared_datasets.test.data[0],
        ),
    )

    for dataset, raw_image in samples:
        image, _ = dataset[0]

        expected = raw_image.to(torch.float32) / 255.0
        expected = (expected - mean) / std
        expected = expected.unsqueeze(0)

        torch.testing.assert_close(image, expected)


def test_evaluation_transforms_are_deterministic(
    mock_mnist: None,
    tmp_path: Path,
) -> None:
    """Keep evaluation deterministic even with training augmentation."""
    prepared = create_datasets(
        data_dir=tmp_path,
        augmentation_config=default_augmentation_config(),
    )

    for dataset in (prepared.val, prepared.test):
        first, _ = dataset[0]
        second, _ = dataset[0]

        torch.testing.assert_close(
            first,
            second,
            rtol=0.0,
            atol=0.0,
        )


# DataLoaders


def test_create_dataloaders_batch_counts(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Calculate batch counts without discarding samples."""
    loaders = create_dataloaders(
        prepared_datasets,
        batch_size=8,
    )

    assert len(loaders.train) == 10
    assert len(loaders.val) == 3
    assert len(loaders.test) == 3


def test_dataloader_batch_shapes(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Verify batched image and label dimensions."""
    loaders = create_dataloaders(
        prepared_datasets,
        batch_size=8,
    )

    for loader in (
        loaders.train,
        loaders.val,
        loaders.test,
    ):
        images, labels = next(iter(loader))

        assert images.shape == (8, *INPUT_SHAPE)
        assert labels.shape == (8,)

        assert images.dtype == torch.float32
        assert labels.dtype == torch.long


def test_dataloader_sampler_types(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Shuffle training samples but preserve evaluation order."""
    loaders = create_dataloaders(
        prepared_datasets,
        batch_size=8,
    )

    assert isinstance(loaders.train.sampler, RandomSampler)
    assert isinstance(loaders.val.sampler, SequentialSampler)
    assert isinstance(loaders.test.sampler, SequentialSampler)


def test_training_dataloader_shuffle_is_reproducible(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Produce reproducible sampling with identical seeds."""
    first = create_dataloaders(
        prepared_datasets,
        batch_size=8,
        seed=42,
    )

    second = create_dataloaders(
        prepared_datasets,
        batch_size=8,
        seed=42,
    )

    assert list(first.train.sampler) == list(second.train.sampler)


def test_dataloader_retains_partial_batches(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Retain the final incomplete evaluation batch."""
    loaders = create_dataloaders(
        prepared_datasets,
        batch_size=8,
    )

    for loader in (loaders.val, loaders.test):
        batch_sizes = [images.size(0) for images, _ in loader]

        assert batch_sizes == [8, 8, 4]
        assert sum(batch_sizes) == 20


def test_dataloader_configuration(
    prepared_datasets: MNISTDatasets,
) -> None:
    """Forward DataLoader configuration correctly."""
    loaders = create_dataloaders(
        prepared_datasets,
        batch_size=16,
        num_workers=0,
        pin_memory=False,
    )

    for loader in (
        loaders.train,
        loaders.val,
        loaders.test,
    ):
        assert loader.batch_size == 16
        assert loader.num_workers == 0
        assert loader.pin_memory is False
        assert loader.drop_last is False


@pytest.mark.parametrize("batch_size", [0, -1])
def test_create_dataloaders_rejects_invalid_batch_size(
    prepared_datasets: MNISTDatasets,
    batch_size: int,
) -> None:
    """Reject non-positive batch sizes."""
    with pytest.raises(ValueError, match="batch_size"):
        create_dataloaders(
            prepared_datasets,
            batch_size=batch_size,
        )


@pytest.mark.parametrize("num_workers", [-1, -2])
def test_create_dataloaders_rejects_invalid_workers(
    prepared_datasets: MNISTDatasets,
    num_workers: int,
) -> None:
    """Reject negative worker counts."""
    with pytest.raises(ValueError, match="num_workers"):
        create_dataloaders(
            prepared_datasets,
            num_workers=num_workers,
        )


# Independent test DataLoader


def test_create_test_dataloader(
    mock_mnist: None,
    tmp_path: Path,
    normalization_stats: NormalizationStats,
) -> None:
    """Load the test dataset independently."""
    loader = create_test_dataloader(
        data_dir=tmp_path,
        stats=normalization_stats,
        batch_size=8,
        download=False,
    )

    dataset = loader.dataset

    assert isinstance(dataset, FakeMNIST)
    assert len(dataset) == 20
    assert len(loader) == 3

    assert isinstance(loader.sampler, SequentialSampler)

    assert dataset.train is False
    assert dataset.download_requested is False


def test_test_dataloader_uses_provided_statistics(
    mock_mnist: None,
    tmp_path: Path,
) -> None:
    """Normalize test images using supplied statistics."""
    stats = NormalizationStats(
        mean=0.4,
        std=0.2,
    )

    loader = create_test_dataloader(
        data_dir=tmp_path,
        stats=stats,
        batch_size=4,
    )

    dataset = loader.dataset

    assert isinstance(dataset, FakeMNIST)

    images, _ = next(iter(loader))

    expected = dataset.data[:4].to(torch.float32) / 255.0
    expected = (expected - stats.mean) / stats.std
    expected = expected.unsqueeze(1)

    torch.testing.assert_close(images, expected)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_test_dataloader_rejects_invalid_batch_size(
    mock_mnist: None,
    tmp_path: Path,
    normalization_stats: NormalizationStats,
    batch_size: int,
) -> None:
    """Reject invalid independent evaluation batch sizes."""
    with pytest.raises(ValueError, match="batch_size"):
        create_test_dataloader(
            data_dir=tmp_path,
            stats=normalization_stats,
            batch_size=batch_size,
        )


def test_test_dataloader_rejects_invalid_workers(
    mock_mnist: None,
    tmp_path: Path,
    normalization_stats: NormalizationStats,
) -> None:
    """Reject negative evaluation worker counts."""
    with pytest.raises(ValueError, match="num_workers"):
        create_test_dataloader(
            data_dir=tmp_path,
            stats=normalization_stats,
            num_workers=-1,
        )
