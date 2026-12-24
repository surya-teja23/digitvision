"""Configuration for the DigitVision backend."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from digitvision.ml.config import (
    DEFAULT_INFERENCE_DEVICE,
    MODEL_PATH,
    PROJECT_ROOT,
)

load_dotenv(PROJECT_ROOT / ".env")

API_TITLE = "DigitVision API"
API_DESCRIPTION = "Handwritten digit recognition using PyTorch."
API_VERSION = "0.1.0"
API_PREFIX = "/api/v1"

MAX_UPLOAD_SIZE = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096

ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})


def get_allowed_origins() -> tuple[str, ...]:
    origins = os.getenv(
        "DIGITVISION_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )

    return tuple(origin.strip() for origin in origins.split(",") if origin.strip())


@dataclass(frozen=True, slots=True)
class BackendConfig:
    model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("DIGITVISION_MODEL_PATH", str(MODEL_PATH))
        )
    )
    device: str = field(
        default_factory=lambda: os.getenv(
            "DIGITVISION_DEVICE",
            DEFAULT_INFERENCE_DEVICE,
        )
    )
    max_upload_size: int = MAX_UPLOAD_SIZE
    max_image_pixels: int = MAX_IMAGE_PIXELS
    allowed_image_formats: frozenset[str] = ALLOWED_IMAGE_FORMATS
    allowed_origins: tuple[str, ...] = field(default_factory=get_allowed_origins)

    def __post_init__(self) -> None:
        if not self.model_path.is_absolute():
            object.__setattr__(
                self,
                "model_path",
                PROJECT_ROOT / self.model_path,
            )

        if self.max_upload_size <= 0:
            raise ValueError("Maximum upload size must be positive.")

        if self.max_image_pixels <= 0:
            raise ValueError("Maximum image pixels must be positive.")

        if not self.allowed_image_formats:
            raise ValueError("At least one image format must be allowed.")

        if not self.device.strip():
            raise ValueError("Inference device must not be empty.")
