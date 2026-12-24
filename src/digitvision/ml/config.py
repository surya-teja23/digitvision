"""Shared configuration defaults for DigitVision machine learning."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Required, TypedDict

# Dataset configuration
DEFAULT_SEED: Final[int] = 42
DEFAULT_TRAIN_RATIO: Final[float] = 0.8

# Image configuration
IMAGE_SIZE: Final[int] = 28

IMAGE_HEIGHT: Final[int] = IMAGE_SIZE
IMAGE_WIDTH: Final[int] = IMAGE_SIZE
NUM_CHANNELS: Final[int] = 1
NUM_CLASSES: Final[int] = 10

INPUT_SHAPE: Final[tuple[int, int, int]] = (
    NUM_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
)

# Project directories
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]

DATA_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"

CHECKPOINT_DIR: Final[Path] = MODELS_DIR / "checkpoints"
SAVED_MODELS_DIR: Final[Path] = MODELS_DIR / "saved"
RESULTS_DIR: Final[Path] = MODELS_DIR / "results"

MODEL_PATH: Final[Path] = SAVED_MODELS_DIR / "digitvision_cnn.pth"

# Training configuration
DEFAULT_OPTIMIZER: Final = "AdamW"
DEFAULT_SCHEDULER: Final = "CosineAnnealingLR"
DEFAULT_ETA_MIN: Final[float] = 1e-5
DEFAULT_DETERMINISTIC: Final[bool] = True

# Artifact configuration
ARTIFACT_FORMAT_VERSION: Final[int] = 1

# Image preprocessing configuration
DIGIT_SIZE: Final[int] = 20
FOREGROUND_THRESHOLD: Final[int] = 20

# Training defaults
DEFAULT_BATCH_SIZE: Final[int] = 64
DEFAULT_EPOCHS: Final[int] = 15
DEFAULT_LEARNING_RATE: Final[float] = 1e-3
DEFAULT_WEIGHT_DECAY: Final[float] = 1e-4

# DataLoader defaults
DEFAULT_NUM_WORKERS: Final[int] = 0
DEFAULT_PIN_MEMORY: Final[bool] = False

# Inference defaults
DEFAULT_INFERENCE_DEVICE: Final[str] = "cpu"


class RandomAffineConfig(TypedDict, total=False):
    """Configuration for random affine augmentation."""

    degrees: Required[float | tuple[float, float]]
    translate: tuple[float, float]
    scale: tuple[float, float]
    shear: float | tuple[float, float]


class AugmentationConfig(TypedDict, total=False):
    """Supported training augmentation configurations."""

    RandomAffine: RandomAffineConfig


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Configuration of the MNIST CNN architecture."""

    input_shape: tuple[int, int, int] = INPUT_SHAPE
    out_channels: tuple[int, ...] = (32, 64, 128)
    conv_kernel_sizes: int | tuple[int, ...] = 3
    paddings: int | tuple[int, ...] = 1
    pool_kernel_sizes: int | tuple[int, ...] = 2
    pool_strides: int | tuple[int, ...] = 2
    hidden_dims: tuple[int, ...] = (128,)
    dropout: float = 0.25
    num_classes: int = NUM_CLASSES
    batch_norm: bool = True
    convs_per_block: int | tuple[int, ...] = (2, 2, 2)
    pooling: Literal["max", "avg"] = "max"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Configuration for a model training run."""

    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    train_ratio: float = DEFAULT_TRAIN_RATIO
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    optimizer: Literal["AdamW", "Adam", "SGD"] = DEFAULT_OPTIMIZER
    scheduler: Literal["CosineAnnealingLR"] | None = DEFAULT_SCHEDULER
    eta_min: float = DEFAULT_ETA_MIN
    deterministic: bool = DEFAULT_DETERMINISTIC
    augmentation: AugmentationConfig | None = None

    def __post_init__(self) -> None:
        """Validate training configuration values."""
        if self.epochs < 1:
            raise ValueError("epochs must be positive.")

        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")

        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative.")

        if not 0.0 < self.train_ratio < 1.0:
            raise ValueError("train_ratio must be between 0 and 1.")

        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")

        if (self.scheduler is not None) and (
            not 0.0 <= self.eta_min <= self.learning_rate
        ):
            raise ValueError("eta_min must be between zero and learning_rate.")


def default_augmentation_config() -> AugmentationConfig:
    """Return augmentation settings from the selected CNN experiment."""
    return {
        "RandomAffine": {
            "degrees": 10,
            "translate": (0.1, 0.1),
            "scale": (0.9, 1.1),
            "shear": 5,
        }
    }
