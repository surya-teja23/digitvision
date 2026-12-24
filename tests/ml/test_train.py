"""Tests for DigitVision model training utilities."""

import math
import random
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import pytest
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from digitvision.ml import train
from digitvision.ml.config import (
    ARTIFACT_FORMAT_VERSION,
    DEFAULT_SEED,
    IMAGE_SIZE,
    INPUT_SHAPE,
    NUM_CLASSES,
    ModelConfig,
    TrainingConfig,
)
from digitvision.ml.dataset import NormalizationStats
from digitvision.ml.model import MNISTCNN
from digitvision.ml.train import (
    EpochMetrics,
    TrainingHistory,
    TrainingResult,
    create_optimizer,
    create_scheduler,
    evaluate_one_epoch,
    fit,
    resolve_device,
    save_model_artifact,
    set_seed,
    train_one_epoch,
)

# Random seed and reproducibility


def test_set_seed_reproducibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reproducible Python and PyTorch random values."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Restore backend settings after the test.
    monkeypatch.setattr(
        torch.backends.cudnn,
        "deterministic",
        torch.backends.cudnn.deterministic,
    )
    monkeypatch.setattr(
        torch.backends.cudnn,
        "benchmark",
        torch.backends.cudnn.benchmark,
    )

    python_state = random.getstate()

    try:
        with torch.random.fork_rng(devices=[]):
            set_seed(DEFAULT_SEED)

            first_python = random.random()
            first_tensor = torch.rand(5)

            set_seed(DEFAULT_SEED)

            second_python = random.random()
            second_tensor = torch.rand(5)

        assert first_python == second_python

        torch.testing.assert_close(
            first_tensor,
            second_tensor,
            rtol=0.0,
            atol=0.0,
        )
    finally:
        random.setstate(python_state)


# Device selection


def test_resolve_explicit_cpu_device() -> None:
    """Support explicitly requested CPU execution."""
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_torch_device() -> None:
    """Support an existing torch.device instance."""
    device = torch.device("cpu")

    assert resolve_device(device) == device


def test_resolve_device_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatically select CPU when CUDA is unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert resolve_device() == torch.device("cpu")


def test_resolve_device_with_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatically select CUDA when available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert resolve_device() == torch.device("cuda")


def test_resolve_explicit_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Support explicitly requested CUDA execution."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert resolve_device("cuda") == torch.device("cuda")


def test_resolve_unavailable_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject explicitly requested but unavailable CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


# Optimizer creation


def test_create_adamw_optimizer(model: MNISTCNN) -> None:
    """Create the default AdamW optimizer."""
    config = TrainingConfig(optimizer="AdamW")

    optimizer = create_optimizer(model, config)

    assert isinstance(optimizer, optim.AdamW)


def test_create_adam_optimizer(model: MNISTCNN) -> None:
    """Support the Adam optimizer."""
    config = TrainingConfig(optimizer="Adam")

    optimizer = create_optimizer(model, config)

    assert isinstance(optimizer, optim.Adam)


def test_create_sgd_optimizer(model: MNISTCNN) -> None:
    """Support stochastic gradient descent."""
    config = TrainingConfig(optimizer="SGD")

    optimizer = create_optimizer(model, config)

    assert isinstance(optimizer, optim.SGD)


def test_optimizer_hyperparameters(model: MNISTCNN) -> None:
    """Forward learning rate and weight decay to the optimizer."""
    config = TrainingConfig(
        learning_rate=0.005,
        weight_decay=0.001,
    )

    optimizer = create_optimizer(model, config)

    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(0.005)
        assert group["weight_decay"] == pytest.approx(0.001)


def test_optimizer_contains_model_parameters(
    model: MNISTCNN,
) -> None:
    """Ensure the optimizer references the actual model parameters."""
    optimizer = create_optimizer(
        model,
        TrainingConfig(),
    )

    model_parameter_ids = {id(parameter) for parameter in model.parameters()}

    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    assert optimizer_parameter_ids == model_parameter_ids


# Learning rate scheduler


def test_create_cosine_scheduler(model: MNISTCNN) -> None:
    """Create a correctly configured cosine annealing scheduler."""
    config = TrainingConfig(
        epochs=5,
        learning_rate=0.001,
        eta_min=0.00001,
        scheduler="CosineAnnealingLR",
    )

    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    assert isinstance(
        scheduler,
        optim.lr_scheduler.CosineAnnealingLR,
    )

    assert scheduler.T_max == 5
    assert scheduler.eta_min == pytest.approx(0.00001)


def test_create_scheduler_disabled(model: MNISTCNN) -> None:
    """Return no scheduler when scheduling is disabled."""
    config = TrainingConfig(scheduler=None)

    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    assert scheduler is None


def test_cosine_scheduler_learning_rate(model: MNISTCNN) -> None:
    """Reduce the learning rate toward eta_min."""
    config = TrainingConfig(
        epochs=5,
        learning_rate=0.001,
        eta_min=0.00001,
    )

    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    assert scheduler is not None

    learning_rates = [float(optimizer.param_groups[0]["lr"])]

    for _ in range(config.epochs):
        optimizer.step()
        scheduler.step()

        learning_rates.append(float(optimizer.param_groups[0]["lr"]))

    assert learning_rates[0] == pytest.approx(config.learning_rate)

    assert learning_rates[-1] == pytest.approx(config.eta_min)

    assert all(current >= following for current, following in pairwise(learning_rates))


# Training loop


def test_train_one_epoch_returns_valid_metrics(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Return finite loss and percentage accuracy."""
    optimizer = create_optimizer(
        model,
        TrainingConfig(),
    )

    metrics = train_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
    )

    assert isinstance(metrics, EpochMetrics)
    assert math.isfinite(metrics.loss)
    assert metrics.loss >= 0.0
    assert 0.0 <= metrics.accuracy <= 100.0


def test_train_one_epoch_updates_parameters(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Ensure training modifies model parameters."""
    original_parameters = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }

    optimizer = create_optimizer(
        model,
        TrainingConfig(),
    )

    train_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
    )

    assert any(
        not torch.equal(
            parameter.detach(),
            original_parameters[name],
        )
        for name, parameter in model.named_parameters()
    )


def test_train_one_epoch_enables_training_mode(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Switch the model to training mode automatically."""
    model.eval()

    optimizer = create_optimizer(
        model,
        TrainingConfig(),
    )

    train_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
    )

    assert all(module.training for module in model.modules())


def test_train_one_epoch_rejects_empty_loader(
    model: MNISTCNN,
    device: torch.device,
) -> None:
    """Reject training when no samples are available."""
    dataset = TensorDataset(
        torch.empty((0, *INPUT_SHAPE)),
        torch.empty((0,), dtype=torch.long),
    )

    loader = DataLoader(dataset, batch_size=4)

    optimizer = create_optimizer(
        model,
        TrainingConfig(),
    )

    with pytest.raises(ValueError):
        train_one_epoch(
            model=model,
            loader=loader,
            criterion=nn.CrossEntropyLoss(),
            optimizer=optimizer,
            device=device,
        )


# Evaluation loop


def test_evaluate_one_epoch_returns_valid_metrics(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Return finite evaluation loss and percentage accuracy."""
    metrics = evaluate_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert isinstance(metrics, EpochMetrics)
    assert math.isfinite(metrics.loss)
    assert metrics.loss >= 0.0
    assert 0.0 <= metrics.accuracy <= 100.0


def test_evaluate_one_epoch_preserves_model_state(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Ensure evaluation does not modify parameters or buffers."""
    original_state = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }

    evaluate_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(
            tensor,
            original_state[name],
            rtol=0.0,
            atol=0.0,
        )


def test_evaluate_one_epoch_disables_training_mode(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Automatically switch the model to evaluation mode."""
    model.train()

    evaluate_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert all(not module.training for module in model.modules())


def test_evaluate_one_epoch_does_not_create_gradients(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Ensure evaluation does not calculate parameter gradients."""
    model.zero_grad(set_to_none=True)

    evaluate_one_epoch(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluate_one_epoch_rejects_empty_loader(
    model: MNISTCNN,
    device: torch.device,
) -> None:
    """Reject evaluation when no samples are available."""
    dataset = TensorDataset(
        torch.empty((0, *INPUT_SHAPE)),
        torch.empty((0,), dtype=torch.long),
    )

    loader = DataLoader(dataset, batch_size=4)

    with pytest.raises(ValueError):
        evaluate_one_epoch(
            model=model,
            loader=loader,
            criterion=nn.CrossEntropyLoss(),
            device=device,
        )


def test_evaluate_one_epoch_metric_calculation(
    device: torch.device,
) -> None:
    """Verify sample-weighted loss and exact classification accuracy."""
    logits = torch.tensor(
        [
            [4.0, 1.0],
            [1.0, 4.0],
            [4.0, 1.0],
            [1.0, 4.0],
            [4.0, 1.0],
        ]
    )

    labels = torch.tensor([0, 1, 1, 1, 0])

    dataset = TensorDataset(logits, labels)
    loader = DataLoader(dataset, batch_size=2)

    model = nn.Identity()
    criterion = nn.CrossEntropyLoss()

    metrics = evaluate_one_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
    )

    expected_loss = criterion(logits, labels).item()

    assert metrics.loss == pytest.approx(expected_loss)
    assert metrics.accuracy == pytest.approx(80.0)


# Training history


def test_training_history_defaults() -> None:
    """Initialize an empty training history."""
    history = TrainingHistory()

    assert history.train_losses == []
    assert history.train_accuracies == []
    assert history.val_losses == []
    assert history.val_accuracies == []
    assert history.learning_rates == []


def test_training_histories_are_independent() -> None:
    """Prevent mutable history lists from being shared."""
    first = TrainingHistory()
    second = TrainingHistory()

    first.train_losses.append(0.5)
    first.train_accuracies.append(90.0)
    first.val_losses.append(0.4)
    first.val_accuracies.append(92.0)
    first.learning_rates.append(0.001)

    assert second.train_losses == []
    assert second.train_accuracies == []
    assert second.val_losses == []
    assert second.val_accuracies == []
    assert second.learning_rates == []


# Training orchestration


@pytest.fixture
def fitted_result(
    model: MNISTCNN,
    model_config: ModelConfig,
    sample_dataloader: DataLoader,
    normalization_stats: NormalizationStats,
    device: torch.device,
    tmp_path: Path,
) -> TrainingResult:
    """Run a small real training session on synthetic data."""
    config = TrainingConfig(
        epochs=2,
        batch_size=4,
        scheduler=None,
    )

    optimizer = create_optimizer(model, config)

    return fit(
        model=model,
        train_loader=sample_dataloader,
        val_loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
        model_config=model_config,
        training_config=config,
        stats=normalization_stats,
        checkpoint_path=tmp_path / "checkpoints" / "best.pth",
        experiment_name="test_training",
        scheduler=None,
    )


def test_fit_returns_training_result(
    fitted_result: TrainingResult,
) -> None:
    """Return a valid training result."""
    assert isinstance(fitted_result, TrainingResult)

    assert 1 <= fitted_result.best_epoch <= 2

    assert math.isfinite(fitted_result.best_val_loss)
    assert fitted_result.best_val_loss >= 0.0

    assert 0.0 <= fitted_result.best_val_accuracy <= 100.0

    assert fitted_result.training_duration_seconds >= 0.0


def test_fit_records_training_history(
    fitted_result: TrainingResult,
) -> None:
    """Record training and validation metrics for every epoch."""
    history = fitted_result.history

    assert len(history.train_losses) == 2
    assert len(history.train_accuracies) == 2
    assert len(history.val_losses) == 2
    assert len(history.val_accuracies) == 2
    assert len(history.learning_rates) == 2


def test_fit_creates_checkpoint(
    fitted_result: TrainingResult,
) -> None:
    """Save the best checkpoint to disk."""
    assert fitted_result.checkpoint_path.is_file()


def test_checkpoint_contains_required_fields(
    fitted_result: TrainingResult,
) -> None:
    """Verify the checkpoint contains training state."""
    checkpoint = torch.load(
        fitted_result.checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    required_fields = {
        "experiment_name",
        "model_name",
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "model_config",
        "training_config",
        "val_loss",
        "val_accuracy",
        "train_mean",
        "train_std",
        "seed",
        "saved_at",
    }

    assert required_fields.issubset(checkpoint)


def test_checkpoint_matches_best_metrics(
    fitted_result: TrainingResult,
) -> None:
    """Ensure checkpoint metadata matches the training result."""
    checkpoint = torch.load(
        fitted_result.checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == fitted_result.best_epoch

    assert checkpoint["val_loss"] == pytest.approx(fitted_result.best_val_loss)

    assert checkpoint["val_accuracy"] == pytest.approx(fitted_result.best_val_accuracy)


def test_fit_restores_best_model_state(
    model: MNISTCNN,
    fitted_result: TrainingResult,
) -> None:
    """Restore the best checkpoint rather than the final epoch."""
    checkpoint = torch.load(
        fitted_result.checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    saved_state = checkpoint["model_state_dict"]

    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(
            tensor,
            saved_state[name],
            rtol=0.0,
            atol=0.0,
        )


def test_fit_leaves_model_in_evaluation_mode(
    model: MNISTCNN,
    fitted_result: TrainingResult,
) -> None:
    """Leave the restored model ready for inference."""
    assert all(not module.training for module in model.modules())


def test_fit_selects_best_epoch(
    model: MNISTCNN,
    model_config: ModelConfig,
    sample_dataloader: DataLoader,
    normalization_stats: NormalizationStats,
    device: torch.device,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select highest validation accuracy, then lowest loss."""
    validation_metrics = iter(
        [
            EpochMetrics(loss=0.5, accuracy=90.0),
            EpochMetrics(loss=0.4, accuracy=95.0),
            EpochMetrics(loss=0.3, accuracy=95.0),
            EpochMetrics(loss=0.2, accuracy=94.0),
        ]
    )

    monkeypatch.setattr(
        train,
        "train_one_epoch",
        lambda *args, **kwargs: EpochMetrics(
            loss=0.5,
            accuracy=90.0,
        ),
    )

    monkeypatch.setattr(
        train,
        "evaluate_one_epoch",
        lambda *args, **kwargs: next(validation_metrics),
    )

    config = TrainingConfig(
        epochs=4,
        scheduler=None,
    )

    optimizer = create_optimizer(model, config)

    result = fit(
        model=model,
        train_loader=sample_dataloader,
        val_loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
        model_config=model_config,
        training_config=config,
        stats=normalization_stats,
        checkpoint_path=tmp_path / "best.pth",
        experiment_name="test_best_epoch",
        scheduler=None,
    )

    assert result.best_epoch == 3
    assert result.best_val_accuracy == pytest.approx(95.0)
    assert result.best_val_loss == pytest.approx(0.3)

    assert result.history.val_accuracies == [
        90.0,
        95.0,
        95.0,
        94.0,
    ]


# Deployment artifact


@pytest.fixture
def exported_artifact_path(
    model: MNISTCNN,
    model_config: ModelConfig,
    normalization_stats: NormalizationStats,
    fitted_result: TrainingResult,
    tmp_path: Path,
) -> Path:
    """Export a model artifact using the actual export function."""
    output_path = tmp_path / "saved" / "test_model.pth"

    save_model_artifact(
        model=model,
        model_config=model_config,
        stats=normalization_stats,
        result=fitted_result,
        experiment_name="test_training",
        output_path=output_path,
    )

    return output_path


def test_save_model_artifact_creates_file(
    exported_artifact_path: Path,
) -> None:
    """Create the deployment artifact and its parent directory."""
    assert exported_artifact_path.is_file()


def test_model_artifact_required_fields(
    exported_artifact_path: Path,
) -> None:
    """Verify the deployment artifact structure."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    required_fields = {
        "format_version",
        "model_name",
        "experiment_name",
        "dataset",
        "exported_at",
        "model_config",
        "model_state_dict",
        "preprocessing_config",
        "class_labels",
        "metadata",
    }

    assert required_fields.issubset(artifact)


def test_model_artifact_metadata(
    exported_artifact_path: Path,
    model: MNISTCNN,
    fitted_result: TrainingResult,
) -> None:
    """Verify model identity and training metadata."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    assert artifact["format_version"] == ARTIFACT_FORMAT_VERSION
    assert artifact["model_name"] == "MNISTCNN"
    assert artifact["dataset"] == "MNIST"
    assert artifact["experiment_name"] == "test_training"

    metadata = artifact["metadata"]

    assert metadata["best_epoch"] == fitted_result.best_epoch

    assert metadata["total_parameters"] == sum(
        parameter.numel() for parameter in model.parameters()
    )

    assert metadata["validation_accuracy"] == pytest.approx(
        fitted_result.best_val_accuracy
    )

    assert metadata["validation_loss"] == pytest.approx(fitted_result.best_val_loss)


def test_model_artifact_preprocessing_config(
    exported_artifact_path: Path,
    normalization_stats: NormalizationStats,
) -> None:
    """Preserve the preprocessing configuration used during training."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    config = artifact["preprocessing_config"]

    assert config["image_size"] == [IMAGE_SIZE, IMAGE_SIZE]
    assert config["num_channels"] == 1
    assert config["color_mode"] == "L"
    assert config["pixel_range"] == [0.0, 1.0]

    assert config["mean"] == pytest.approx([normalization_stats.mean])

    assert config["std"] == pytest.approx([normalization_stats.std])


def test_model_artifact_class_labels(
    exported_artifact_path: Path,
) -> None:
    """Preserve the mapping between output indices and digit labels."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    assert artifact["class_labels"] == list(range(NUM_CLASSES))


def test_model_artifact_excludes_training_state(
    exported_artifact_path: Path,
) -> None:
    """Exclude optimizer and scheduler state from deployment artifacts."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    assert "optimizer_state_dict" not in artifact
    assert "scheduler_state_dict" not in artifact
    assert "training_config" not in artifact


def test_model_artifact_state_is_on_cpu(
    exported_artifact_path: Path,
) -> None:
    """Store model tensors in a portable CPU representation."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    assert all(
        tensor.device.type == "cpu" for tensor in artifact["model_state_dict"].values()
    )


def test_model_artifact_can_restore_model(
    exported_artifact_path: Path,
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Reconstruct the exported model and reproduce its outputs."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    restored_model = MNISTCNN(**artifact["model_config"])

    restored_model.load_state_dict(
        artifact["model_state_dict"],
        strict=True,
    )

    model.eval()
    restored_model.eval()

    images, _ = sample_batch

    with torch.inference_mode():
        original_outputs = model(images)
        restored_outputs = restored_model(images)

    torch.testing.assert_close(
        original_outputs,
        restored_outputs,
    )


def test_model_artifact_preserves_model_config(
    exported_artifact_path: Path,
    model_config: ModelConfig,
) -> None:
    """Preserve the architecture configuration used during training."""
    artifact = torch.load(
        exported_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    assert artifact["model_config"] == asdict(model_config)
