"""Shared fixtures for DigitVision machine learning tests."""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

from digitvision.ml.config import (
    ARTIFACT_FORMAT_VERSION,
    DEFAULT_SEED,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    INPUT_SHAPE,
    NUM_CHANNELS,
    NUM_CLASSES,
    ModelConfig,
)
from digitvision.ml.dataset import NormalizationStats
from digitvision.ml.model import MNISTCNN


@pytest.fixture
def device() -> torch.device:
    """Return a CPU device for hardware-independent testing."""
    return torch.device("cpu")


@pytest.fixture
def model_config() -> ModelConfig:
    """Return a lightweight CNN configuration for testing."""
    return ModelConfig(
        out_channels=(8, 16),
        hidden_dims=(32,),
        dropout=0.0,
        batch_norm=False,
        convs_per_block=(1, 1),
    )


@pytest.fixture
def model(
    model_config: ModelConfig,
    device: torch.device,
) -> MNISTCNN:
    """Return a freshly initialized CNN."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(DEFAULT_SEED)
        model = MNISTCNN(**asdict(model_config))

    return model.to(device)


@pytest.fixture
def normalization_stats() -> NormalizationStats:
    """Return representative MNIST normalization statistics."""
    return NormalizationStats(
        mean=0.1307,
        std=0.3081,
    )


@pytest.fixture
def sample_image() -> Image.Image:
    """Return a synthetic black digit on a white background."""
    image = Image.new(
        mode="L",
        size=(200, 200),
        color=255,
    )

    draw = ImageDraw.Draw(image)

    draw.line(
        [(50, 40), (150, 40), (80, 160)],
        fill=0,
        width=15,
    )

    return image


@pytest.fixture
def blank_image() -> Image.Image:
    """Return a blank image containing no handwritten digit."""
    return Image.new(
        mode="L",
        size=(200, 200),
        color=255,
    )


@pytest.fixture
def sample_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Return a reproducible batch of synthetic images and labels."""
    generator = torch.Generator().manual_seed(DEFAULT_SEED)

    images = torch.rand(
        (8, *INPUT_SHAPE),
        generator=generator,
    )

    labels = torch.randint(
        low=0,
        high=NUM_CLASSES,
        size=(8,),
        generator=generator,
    )

    return images, labels


@pytest.fixture
def sample_dataset(
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> TensorDataset:
    """Return a small synthetic classification dataset."""
    images, labels = sample_batch

    return TensorDataset(images, labels)


@pytest.fixture
def sample_dataloader(
    sample_dataset: TensorDataset,
) -> DataLoader:
    """Return a DataLoader containing synthetic samples."""
    return DataLoader(
        sample_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )


@pytest.fixture
def model_artifact_path(
    tmp_path: Path,
    model: MNISTCNN,
    model_config: ModelConfig,
    normalization_stats: NormalizationStats,
) -> Path:
    """Create a temporary model artifact for inference tests."""
    artifact_path = tmp_path / "test_model.pth"

    artifact = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_name": model.__class__.__name__,
        "experiment_name": "test_cnn",
        "dataset": "MNIST",
        "exported_at": datetime.now(UTC).isoformat(),
        "model_config": asdict(model_config),
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "preprocessing_config": {
            "image_size": [IMAGE_HEIGHT, IMAGE_WIDTH],
            "num_channels": NUM_CHANNELS,
            "color_mode": "L",
            "pixel_range": [0.0, 1.0],
            "mean": [normalization_stats.mean],
            "std": [normalization_stats.std],
        },
        "class_labels": list(range(NUM_CLASSES)),
        "metadata": {
            "total_parameters": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "torch_version": str(torch.__version__),
        },
    }

    torch.save(artifact, artifact_path)

    return artifact_path
