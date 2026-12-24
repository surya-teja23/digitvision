"""Training and checkpointing utilities for handwritten digit recognition."""

import argparse
import math
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import torch
import torchvision
from torch import nn, optim
from torch.utils.data import DataLoader

from digitvision.ml.config import (
    ARTIFACT_FORMAT_VERSION,
    CHECKPOINT_DIR,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DETERMINISTIC,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    INPUT_SHAPE,
    NUM_CHANNELS,
    NUM_CLASSES,
    SAVED_MODELS_DIR,
    ModelConfig,
    TrainingConfig,
    default_augmentation_config,
)
from digitvision.ml.dataset import (
    NormalizationStats,
    create_dataloaders,
    create_datasets,
)
from digitvision.ml.model import MNISTCNN


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Loss and percentage accuracy for one epoch."""

    loss: float
    accuracy: float


@dataclass(slots=True)
class TrainingHistory:
    """Metrics recorded throughout training."""

    train_losses: list[float] = field(default_factory=list)
    train_accuracies: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    val_accuracies: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Results of a completed training run."""

    history: TrainingHistory
    best_epoch: int
    best_val_loss: float
    best_val_accuracy: float
    training_duration_seconds: float
    checkpoint_path: Path


def set_seed(
    seed: int = DEFAULT_SEED,
    deterministic: bool = DEFAULT_DETERMINISTIC,
) -> None:
    """Configure random seeds and cuDNN reproducibility settings."""
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(
    device: str | torch.device | None = None,
) -> torch.device:
    """Resolve an explicit device or automatically select CUDA or CPU."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    resolved = torch.device(device)

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return resolved


def create_optimizer(
    model: nn.Module,
    config: TrainingConfig,
) -> optim.Optimizer:
    """Construct an optimizer from the training configuration."""
    optimizer_registry = {
        "AdamW": optim.AdamW,
        "Adam": optim.Adam,
        "SGD": optim.SGD,
    }

    optimizer_class = optimizer_registry.get(config.optimizer)

    if optimizer_class is None:
        raise ValueError(f"Unsupported optimizer: {config.optimizer!r}.")

    return optimizer_class(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def create_scheduler(
    optimizer: optim.Optimizer,
    config: TrainingConfig,
) -> optim.lr_scheduler.LRScheduler | None:
    """Construct an optional learning rate scheduler."""
    if config.scheduler is None:
        return None

    if config.scheduler == "CosineAnnealingLR":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs,
            eta_min=config.eta_min,
        )

    raise ValueError(f"Unsupported scheduler: {config.scheduler!r}.")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> EpochMetrics:
    """Train the model for one epoch and return aggregate metrics."""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    non_blocking = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training DataLoader is empty.")

    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=100.0 * total_correct / total_samples,
    )


@torch.inference_mode()
def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochMetrics:
    """Evaluate the model without updating its parameters."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    non_blocking = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)

        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader is empty.")

    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=100.0 * total_correct / total_samples,
    )


def fit(
    model: MNISTCNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    stats: NormalizationStats,
    checkpoint_path: Path,
    experiment_name: str,
    scheduler: optim.lr_scheduler.LRScheduler | None = None,
) -> TrainingResult:
    """Train a model and restore its best validation checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history = TrainingHistory()

    best_epoch = 0
    best_val_accuracy = float("-inf")
    best_val_loss = float("inf")
    best_model_state: dict[str, torch.Tensor] | None = None

    start_time = time.perf_counter()

    for epoch in range(1, training_config.epochs + 1):
        learning_rate = float(optimizer.param_groups[0]["lr"])

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_metrics = evaluate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        if not all(
            math.isfinite(value)
            for value in (
                train_metrics.loss,
                train_metrics.accuracy,
                val_metrics.loss,
                val_metrics.accuracy,
            )
        ):
            raise RuntimeError(f"Non-finite training metrics at epoch {epoch}.")

        history.train_losses.append(train_metrics.loss)
        history.train_accuracies.append(train_metrics.accuracy)
        history.val_losses.append(val_metrics.loss)
        history.val_accuracies.append(val_metrics.accuracy)
        history.learning_rates.append(learning_rate)

        if scheduler is not None:
            scheduler.step()

        improved = val_metrics.accuracy > best_val_accuracy or (
            val_metrics.accuracy == best_val_accuracy
            and val_metrics.loss < best_val_loss
        )

        if improved:
            best_epoch = epoch
            best_val_accuracy = val_metrics.accuracy
            best_val_loss = val_metrics.loss

            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

            checkpoint = {
                "experiment_name": experiment_name,
                "model_name": model.__class__.__name__,
                "epoch": epoch,
                "model_state_dict": best_model_state,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": (
                    scheduler.state_dict() if scheduler is not None else None
                ),
                "model_config": asdict(model_config),
                "training_config": asdict(training_config),
                "val_loss": best_val_loss,
                "val_accuracy": best_val_accuracy,
                "train_mean": stats.mean,
                "train_std": stats.std,
                "seed": training_config.seed,
                "saved_at": datetime.now(UTC).isoformat(),
            }

            torch.save(checkpoint, checkpoint_path)

        checkpoint_marker = " | Best checkpoint" if improved else ""

        print(
            f"Epoch {epoch:02d}/{training_config.epochs:02d} | "
            f"Train Loss: {train_metrics.loss:.4f} | "
            f"Train Acc: {train_metrics.accuracy:.2f}% | "
            f"Val Loss: {val_metrics.loss:.4f} | "
            f"Val Acc: {val_metrics.accuracy:.2f}% | "
            f"LR: {learning_rate:.6f}"
            f"{checkpoint_marker}"
        )

    training_duration = time.perf_counter() - start_time

    if best_model_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_model_state, strict=True)
    model.eval()

    return TrainingResult(
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_accuracy=best_val_accuracy,
        training_duration_seconds=training_duration,
        checkpoint_path=checkpoint_path,
    )


def save_model_artifact(
    model: MNISTCNN,
    model_config: ModelConfig,
    stats: NormalizationStats,
    result: TrainingResult,
    experiment_name: str,
    output_path: Path,
) -> None:
    """Export a trained MNIST CNN for standalone inference."""
    if model_config.input_shape != INPUT_SHAPE:
        raise ValueError("Unsupported MNIST input shape.")

    if model_config.num_classes != NUM_CLASSES:
        raise ValueError("Unsupported MNIST class count.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_name": model.__class__.__name__,
        "experiment_name": experiment_name,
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
            "mean": [stats.mean],
            "std": [stats.std],
        },
        "class_labels": list(range(NUM_CLASSES)),
        "metadata": {
            "best_epoch": result.best_epoch,
            "total_parameters": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "torch_version": str(torch.__version__),
            "torchvision_version": torchvision.__version__,
            "validation_accuracy": result.best_val_accuracy,
            "validation_loss": result.best_val_loss,
        },
    }

    torch.save(artifact, output_path)


def main() -> None:
    """Run standalone MNIST CNN training."""
    parser = argparse.ArgumentParser(description="Train a DigitVision CNN on MNIST.")

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
    )

    args = parser.parse_args()

    augmentation = None if args.no_augmentation else default_augmentation_config()

    model_config = ModelConfig()

    training_config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        num_workers=args.num_workers,
        augmentation=augmentation,
    )

    set_seed(
        training_config.seed,
        training_config.deterministic,
    )

    device = resolve_device(args.device)

    experiment_name = datetime.now(UTC).strftime("cnn_%Y%m%d_%H%M%S_%f")

    checkpoint_path = CHECKPOINT_DIR / f"{experiment_name}_best.pth"
    output_path = SAVED_MODELS_DIR / f"{experiment_name}.pth"

    print(f"Experiment: {experiment_name}")
    print(f"Device: {device}")

    prepared = create_datasets(
        data_dir=DATA_DIR,
        train_ratio=training_config.train_ratio,
        seed=training_config.seed,
        augmentation_config=training_config.augmentation,
        download=args.download,
    )

    loaders = create_dataloaders(
        prepared,
        batch_size=training_config.batch_size,
        seed=training_config.seed,
        num_workers=training_config.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = MNISTCNN(**asdict(model_config)).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = create_optimizer(model, training_config)
    scheduler = create_scheduler(optimizer, training_config)

    result = fit(
        model=model,
        train_loader=loaders.train,
        val_loader=loaders.val,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        model_config=model_config,
        training_config=training_config,
        stats=prepared.stats,
        checkpoint_path=checkpoint_path,
        experiment_name=experiment_name,
        scheduler=scheduler,
    )

    save_model_artifact(
        model=model,
        model_config=model_config,
        stats=prepared.stats,
        result=result,
        experiment_name=experiment_name,
        output_path=output_path,
    )

    print("\nTraining completed.")
    print(f"Best epoch: {result.best_epoch}")
    print(f"Best validation accuracy: {result.best_val_accuracy:.2f}%")
    print(f"Best validation loss: {result.best_val_loss:.4f}")
    print(f"Duration: {result.training_duration_seconds:.2f}s")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Exported model: {output_path}")


if __name__ == "__main__":
    main()
