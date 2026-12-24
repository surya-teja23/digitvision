"""Shared fixtures for backend tests."""

from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from digitvision.backend.config import BackendConfig
from digitvision.backend.main import create_app
from digitvision.backend.services.predictor import PredictionService
from digitvision.ml.config import (
    ARTIFACT_FORMAT_VERSION,
    DEFAULT_SEED,
    IMAGE_SIZE,
    NUM_CHANNELS,
    NUM_CLASSES,
    ModelConfig,
)
from digitvision.ml.model import MNISTCNN


@pytest.fixture
def model_config() -> ModelConfig:
    return ModelConfig(
        out_channels=(8, 16),
        hidden_dims=(32,),
        dropout=0.0,
        batch_norm=False,
        convs_per_block=(1, 1),
    )


@pytest.fixture
def model_artifact_path(
    tmp_path: Path,
    model_config: ModelConfig,
) -> Path:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(DEFAULT_SEED)
        model = MNISTCNN(**asdict(model_config))

    artifact_path = tmp_path / "test_model.pth"

    artifact = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_name": "MNISTCNN",
        "experiment_name": "test_cnn",
        "dataset": "MNIST",
        "exported_at": datetime.now(UTC).isoformat(),
        "model_config": asdict(model_config),
        "model_state_dict": model.state_dict(),
        "preprocessing_config": {
            "image_size": [IMAGE_SIZE, IMAGE_SIZE],
            "num_channels": NUM_CHANNELS,
            "color_mode": "L",
            "pixel_range": [0.0, 1.0],
            "mean": [0.1307],
            "std": [0.3081],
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


@pytest.fixture
def backend_config(
    model_artifact_path: Path,
) -> BackendConfig:
    return BackendConfig(
        model_path=model_artifact_path,
        device="cpu",
        max_upload_size=1024 * 1024,
        max_image_pixels=1024 * 1024,
        allowed_image_formats=frozenset({"PNG", "JPEG", "WEBP"}),
        allowed_origins=("http://localhost:5173",),
    )


@pytest.fixture
def prediction_service(
    backend_config: BackendConfig,
) -> PredictionService:
    return PredictionService(backend_config)


@pytest.fixture
def app(backend_config: BackendConfig) -> FastAPI:
    return create_app(backend_config)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_image() -> Image.Image:
    image = Image.new("L", (200, 200), color=255)

    draw = ImageDraw.Draw(image)
    draw.line(
        [(50, 40), (150, 40), (80, 160)],
        fill=0,
        width=15,
    )

    return image


@pytest.fixture
def blank_image() -> Image.Image:
    return Image.new("L", (200, 200), color=255)


@pytest.fixture
def image_bytes(sample_image: Image.Image) -> bytes:
    with BytesIO() as buffer:
        sample_image.save(buffer, format="PNG")
        return buffer.getvalue()


@pytest.fixture
def blank_image_bytes(blank_image: Image.Image) -> bytes:
    with BytesIO() as buffer:
        blank_image.save(buffer, format="PNG")
        return buffer.getvalue()
