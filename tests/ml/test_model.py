"""Tests for DigitVision neural network architectures."""

from dataclasses import asdict
from typing import Literal

import pytest
import torch
from torch import nn

from digitvision.ml.config import (
    DEFAULT_SEED,
    INPUT_SHAPE,
    NUM_CLASSES,
    ModelConfig,
)
from digitvision.ml.model import MNISTCNN


def test_model_output_shape(
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Verify that the model produces one logit per class."""
    images, _ = sample_batch

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.shape == (images.size(0), NUM_CLASSES)


@pytest.mark.parametrize("batch_size", [1, 4, 16, 64])
def test_model_supports_different_batch_sizes(
    model: MNISTCNN,
    batch_size: int,
) -> None:
    """Verify that the model supports variable batch sizes."""
    images = torch.zeros(batch_size, *INPUT_SHAPE)

    model.eval()

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.shape == (batch_size, NUM_CLASSES)


def test_model_output_is_finite(
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Ensure model outputs contain no NaN or infinite values."""
    images, _ = sample_batch

    with torch.inference_mode():
        outputs = model(images)

    assert torch.isfinite(outputs).all().item()


def test_model_output_dtype(
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Verify that the model produces floating-point logits."""
    images, _ = sample_batch

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.dtype == torch.float32


def test_production_model_parameter_count() -> None:
    """Verify the parameter count of the selected production CNN."""
    model = MNISTCNN(**asdict(ModelConfig()))

    total_parameters = sum(parameter.numel() for parameter in model.parameters())

    assert total_parameters == 436_202


def test_production_model_feature_shape() -> None:
    """Verify the final convolutional feature map dimensions."""
    model = MNISTCNN(**asdict(ModelConfig()))
    model.eval()

    images = torch.zeros(2, *INPUT_SHAPE)

    with torch.inference_mode():
        features = model.features(images)

    assert features.shape == (2, 128, 3, 3)


def test_production_model_output_shape() -> None:
    """Verify that the production architecture executes successfully."""
    model = MNISTCNN(**asdict(ModelConfig()))
    model.eval()

    images = torch.zeros(2, *INPUT_SHAPE)

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.shape == (2, NUM_CLASSES)


def test_custom_model_architecture() -> None:
    """Verify support for per-block convolution parameters."""
    model = MNISTCNN(
        out_channels=(8, 16),
        conv_kernel_sizes=(3, 5),
        paddings=(1, 2),
        pool_kernel_sizes=(2, 2),
        pool_strides=(2, 2),
        hidden_dims=(64, 32),
        convs_per_block=(1, 2),
        dropout=0.1,
        batch_norm=True,
    )

    model.eval()

    images = torch.zeros(4, *INPUT_SHAPE)

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.shape == (4, NUM_CLASSES)


def test_model_without_hidden_layers() -> None:
    """Support a classifier containing only the output layer."""
    model = MNISTCNN(
        out_channels=(8,),
        hidden_dims=(),
        dropout=0.0,
    )

    images = torch.zeros(2, *INPUT_SHAPE)

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.shape == (2, NUM_CLASSES)


@pytest.mark.parametrize("pooling", ["max", "avg"])
def test_pooling_types(
    pooling: Literal["max", "avg"],
) -> None:
    """Verify support for max pooling and average pooling."""
    model = MNISTCNN(
        out_channels=(8, 16),
        pooling=pooling,
    )

    expected_type = nn.MaxPool2d if pooling == "max" else nn.AvgPool2d

    pooling_layers = [
        module
        for module in model.features.modules()
        if isinstance(module, expected_type)
    ]

    assert len(pooling_layers) == 2

    images = torch.zeros(2, *INPUT_SHAPE)

    with torch.inference_mode():
        features = model.features(images)

    assert features.shape == (2, 16, 7, 7)


@pytest.mark.parametrize("batch_norm", [True, False])
def test_batch_normalization_layers(
    batch_norm: bool,
) -> None:
    """Verify that batch normalization is configurable."""
    model = MNISTCNN(
        out_channels=(8, 16),
        convs_per_block=(2, 2),
        batch_norm=batch_norm,
    )

    normalization_layers = [
        module for module in model.modules() if isinstance(module, nn.BatchNorm2d)
    ]

    expected_count = 4 if batch_norm else 0

    assert len(normalization_layers) == expected_count


def test_batch_norm_statistics_after_initialization() -> None:
    """Ensure shape inference does not modify BatchNorm statistics."""
    model = MNISTCNN(
        out_channels=(8, 16),
        batch_norm=True,
    )

    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.running_mean is not None
            assert module.running_var is not None
            assert module.num_batches_tracked is not None

            torch.testing.assert_close(
                module.running_mean,
                torch.zeros_like(module.running_mean),
            )

            torch.testing.assert_close(
                module.running_var,
                torch.ones_like(module.running_var),
            )

            assert module.num_batches_tracked.item() == 0


@pytest.mark.parametrize("dropout", [0.0, 0.25, 0.5])
def test_dropout_configuration(dropout: float) -> None:
    """Verify that dropout layers use the configured probability."""
    model = MNISTCNN(
        out_channels=(8, 16),
        hidden_dims=(64, 32),
        dropout=dropout,
    )

    dropout_layers = [
        module for module in model.modules() if isinstance(module, nn.Dropout)
    ]

    expected_count = 2 if dropout > 0.0 else 0

    assert len(dropout_layers) == expected_count

    for layer in dropout_layers:
        assert layer.p == pytest.approx(dropout)


def test_convolution_layer_count() -> None:
    """Verify the configured number of convolutions per block."""
    model = MNISTCNN(
        out_channels=(8, 16, 32),
        convs_per_block=(1, 2, 3),
    )

    convolution_layers = [
        module for module in model.modules() if isinstance(module, nn.Conv2d)
    ]

    assert len(convolution_layers) == 6


def test_classifier_output_features() -> None:
    """Verify that the final linear layer matches the class count."""
    model = MNISTCNN(num_classes=5)

    output_layer = model.classifier[-1]

    assert isinstance(output_layer, nn.Linear)
    assert output_layer.out_features == 5

    images = torch.zeros(2, *INPUT_SHAPE)

    with torch.inference_mode():
        outputs = model(images)

    assert outputs.shape == (2, 5)


def test_model_backward_pass(
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Verify that gradients propagate through the network."""
    images, labels = sample_batch

    model.train()
    model.zero_grad(set_to_none=True)

    criterion = nn.CrossEntropyLoss()

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all().item()

    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
        for parameter in model.parameters()
    )


def test_optimizer_updates_parameters(
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Verify that an optimizer step changes model parameters."""
    images, labels = sample_batch

    model.train()

    original_parameters = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer.zero_grad(set_to_none=True)

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()
    optimizer.step()

    parameters_changed = any(
        not torch.equal(
            parameter.detach(),
            original_parameters[name],
        )
        for name, parameter in model.named_parameters()
    )

    assert parameters_changed


def test_eval_mode_produces_consistent_outputs(
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Verify consistent outputs when dropout is disabled in eval mode."""
    images, _ = sample_batch

    model = MNISTCNN(
        out_channels=(8, 16),
        hidden_dims=(32,),
        dropout=0.5,
        batch_norm=True,
    )

    model.eval()

    with torch.inference_mode():
        first_output = model(images)
        second_output = model(images)

    torch.testing.assert_close(
        first_output,
        second_output,
    )


def test_train_and_eval_modes(model: MNISTCNN) -> None:
    """Verify switching between training and evaluation modes."""
    model.train()

    assert all(module.training for module in model.modules())

    model.eval()

    assert all(not module.training for module in model.modules())


def test_state_dict_round_trip(
    model: MNISTCNN,
    model_config: ModelConfig,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Verify that copied model weights reproduce the same outputs."""
    images, _ = sample_batch

    restored_model = MNISTCNN(**asdict(model_config))

    restored_model.load_state_dict(
        model.state_dict(),
        strict=True,
    )

    model.eval()
    restored_model.eval()

    with torch.inference_mode():
        original_outputs = model(images)
        restored_outputs = restored_model(images)

    torch.testing.assert_close(
        original_outputs,
        restored_outputs,
    )


def test_reproducible_model_initialization(
    model_config: ModelConfig,
) -> None:
    """Verify that identical seeds reproduce initial model weights."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(DEFAULT_SEED)
        first_model = MNISTCNN(**asdict(model_config))

        torch.random.default_generator.manual_seed(DEFAULT_SEED)
        second_model = MNISTCNN(**asdict(model_config))

    for first, second in zip(
        first_model.parameters(),
        second_model.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(first, second)


@pytest.mark.parametrize("dropout", [-0.1, 1.1])
def test_invalid_dropout(dropout: float) -> None:
    """Reject dropout probabilities outside the valid range."""
    with pytest.raises(ValueError):
        MNISTCNN(dropout=dropout)


@pytest.mark.parametrize("num_classes", [0, -1])
def test_invalid_num_classes(num_classes: int) -> None:
    """Reject non-positive class counts."""
    with pytest.raises(ValueError):
        MNISTCNN(num_classes=num_classes)


@pytest.mark.parametrize(
    "out_channels",
    [(), (0,), (-8,), (8, 0)],
)
def test_invalid_output_channels(
    out_channels: tuple[int, ...],
) -> None:
    """Reject empty or non-positive convolution channel settings."""
    with pytest.raises(ValueError):
        MNISTCNN(out_channels=out_channels)


def test_mismatched_convolution_kernel_sizes() -> None:
    """Reject per-block parameters with incorrect lengths."""
    with pytest.raises(ValueError):
        MNISTCNN(
            out_channels=(8, 16),
            conv_kernel_sizes=(3, 3, 3),
        )


def test_mismatched_pooling_kernel_sizes() -> None:
    """Reject pooling configurations with incorrect lengths."""
    with pytest.raises(ValueError):
        MNISTCNN(
            out_channels=(8, 16),
            pool_kernel_sizes=(2,),
        )


def test_mismatched_convs_per_block() -> None:
    """Reject convolution counts with incorrect lengths."""
    with pytest.raises(ValueError):
        MNISTCNN(
            out_channels=(8, 16),
            convs_per_block=(1, 2, 3),
        )
