"""Tests for DigitVision machine learning configuration."""

from dataclasses import FrozenInstanceError, replace

import pytest

from digitvision.ml.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_ETA_MIN,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_WEIGHT_DECAY,
    IMAGE_HEIGHT,
    IMAGE_SIZE,
    IMAGE_WIDTH,
    INPUT_SHAPE,
    NUM_CHANNELS,
    NUM_CLASSES,
    ModelConfig,
    TrainingConfig,
    default_augmentation_config,
)


def test_image_constants() -> None:
    """Verify that image dimensions match the MNIST dataset."""
    assert IMAGE_SIZE == 28
    assert IMAGE_HEIGHT == IMAGE_SIZE
    assert IMAGE_WIDTH == IMAGE_SIZE
    assert NUM_CHANNELS == 1
    assert NUM_CLASSES == 10

    assert INPUT_SHAPE == (
        NUM_CHANNELS,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    )


def test_default_model_config() -> None:
    """Verify the selected production CNN configuration."""
    config = ModelConfig()

    assert config.input_shape == INPUT_SHAPE
    assert config.out_channels == (32, 64, 128)
    assert config.conv_kernel_sizes == 3
    assert config.paddings == 1
    assert config.pool_kernel_sizes == 2
    assert config.pool_strides == 2
    assert config.hidden_dims == (128,)
    assert config.dropout == pytest.approx(0.25)
    assert config.num_classes == NUM_CLASSES
    assert config.batch_norm is True
    assert config.convs_per_block == (2, 2, 2)
    assert config.pooling == "max"


def test_custom_model_config() -> None:
    """Verify that custom CNN configurations are supported."""
    config = ModelConfig(
        out_channels=(8, 16),
        hidden_dims=(64, 32),
        dropout=0.1,
        batch_norm=False,
        convs_per_block=(1, 1),
        pooling="avg",
    )

    assert config.out_channels == (8, 16)
    assert config.hidden_dims == (64, 32)
    assert config.dropout == pytest.approx(0.1)
    assert config.batch_norm is False
    assert config.convs_per_block == (1, 1)
    assert config.pooling == "avg"


def test_default_training_config() -> None:
    """Verify default training hyperparameters."""
    config = TrainingConfig()

    assert config.epochs == DEFAULT_EPOCHS
    assert config.batch_size == DEFAULT_BATCH_SIZE
    assert config.learning_rate == DEFAULT_LEARNING_RATE
    assert config.weight_decay == DEFAULT_WEIGHT_DECAY
    assert config.train_ratio == DEFAULT_TRAIN_RATIO
    assert config.seed == DEFAULT_SEED
    assert config.num_workers == DEFAULT_NUM_WORKERS
    assert config.eta_min == DEFAULT_ETA_MIN

    assert config.optimizer == "AdamW"
    assert config.scheduler == "CosineAnnealingLR"
    assert config.deterministic is True
    assert config.augmentation is None


def test_custom_training_config() -> None:
    """Verify that custom training hyperparameters are supported."""
    augmentation = default_augmentation_config()

    config = TrainingConfig(
        epochs=5,
        batch_size=32,
        learning_rate=0.01,
        weight_decay=0.001,
        train_ratio=0.9,
        seed=123,
        num_workers=2,
        optimizer="SGD",
        scheduler=None,
        deterministic=False,
        augmentation=augmentation,
    )

    assert config.epochs == 5
    assert config.batch_size == 32
    assert config.learning_rate == pytest.approx(0.01)
    assert config.weight_decay == pytest.approx(0.001)
    assert config.train_ratio == pytest.approx(0.9)
    assert config.seed == 123
    assert config.num_workers == 2
    assert config.optimizer == "SGD"
    assert config.scheduler is None
    assert config.deterministic is False
    assert config.augmentation == augmentation


@pytest.mark.parametrize("epochs", [0, -1, -10])
def test_invalid_epochs(epochs: int) -> None:
    """Reject non-positive epoch counts."""
    with pytest.raises(ValueError, match="epochs must be positive"):
        TrainingConfig(epochs=epochs)


@pytest.mark.parametrize("batch_size", [0, -1, -64])
def test_invalid_batch_size(batch_size: int) -> None:
    """Reject non-positive batch sizes."""
    with pytest.raises(ValueError, match="batch_size must be positive"):
        TrainingConfig(batch_size=batch_size)


@pytest.mark.parametrize(
    "learning_rate",
    [0.0, -0.001, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_learning_rate(learning_rate: float) -> None:
    """Reject invalid learning rates."""
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=learning_rate)


@pytest.mark.parametrize(
    "weight_decay",
    [-0.001, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_weight_decay(weight_decay: float) -> None:
    """Reject invalid weight decay values."""
    with pytest.raises(ValueError, match="weight_decay"):
        TrainingConfig(weight_decay=weight_decay)


@pytest.mark.parametrize(
    "train_ratio",
    [-0.1, 0.0, 1.0, 1.1, float("nan"), float("inf")],
)
def test_invalid_train_ratio(train_ratio: float) -> None:
    """Reject training ratios outside the valid interval."""
    with pytest.raises(ValueError, match="train_ratio"):
        TrainingConfig(train_ratio=train_ratio)


@pytest.mark.parametrize("num_workers", [-1, -4])
def test_invalid_num_workers(num_workers: int) -> None:
    """Reject negative DataLoader worker counts."""
    with pytest.raises(ValueError, match="num_workers"):
        TrainingConfig(num_workers=num_workers)


@pytest.mark.parametrize(
    "eta_min",
    [-0.001, 0.01, float("inf"), float("nan")],
)
def test_invalid_eta_min(eta_min: float) -> None:
    """Reject invalid minimum scheduler learning rates."""
    with pytest.raises(ValueError, match="eta_min"):
        TrainingConfig(
            learning_rate=0.001,
            eta_min=eta_min,
        )


@pytest.mark.parametrize("eta_min", [0.0, 0.001])
def test_valid_eta_min_boundaries(eta_min: float) -> None:
    """Accept valid minimum learning rate boundaries."""
    config = TrainingConfig(
        learning_rate=0.001,
        eta_min=eta_min,
    )

    assert config.eta_min == eta_min


def test_training_without_scheduler() -> None:
    """Allow training without a learning rate scheduler."""
    config = TrainingConfig(
        scheduler=None,
        learning_rate=0.000001,
    )

    assert config.scheduler is None


def test_model_config_is_frozen() -> None:
    """Prevent reassignment of model configuration fields."""
    config = ModelConfig()

    with pytest.raises(FrozenInstanceError):
        setattr(config, "dropout", 0.5)  # noqa: B010


def test_training_config_is_frozen() -> None:
    """Prevent reassignment of training configuration fields."""
    config = TrainingConfig()

    with pytest.raises(FrozenInstanceError):
        setattr(config, "epochs", 100)  # noqa: B010


def test_replace_training_config() -> None:
    """Create a modified configuration without changing the original."""
    original = TrainingConfig()

    modified = replace(
        original,
        epochs=5,
        batch_size=32,
    )

    assert original.epochs == DEFAULT_EPOCHS
    assert original.batch_size == DEFAULT_BATCH_SIZE

    assert modified.epochs == 5
    assert modified.batch_size == 32


def test_default_augmentation_config() -> None:
    """Verify augmentation settings from the selected experiment."""
    config = default_augmentation_config()

    assert config == {
        "RandomAffine": {
            "degrees": 10,
            "translate": (0.1, 0.1),
            "scale": (0.9, 1.1),
            "shear": 5,
        }
    }


def test_augmentation_configs_are_independent() -> None:
    """Ensure augmentation configurations do not share mutable state."""
    first = default_augmentation_config()
    second = default_augmentation_config()

    assert first == second
    assert first is not second

    first["RandomAffine"]["degrees"] = 20

    assert first["RandomAffine"]["degrees"] == 20
    assert second["RandomAffine"]["degrees"] == 10
