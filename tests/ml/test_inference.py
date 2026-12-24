"""Tests for DigitVision model inference utilities."""

import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageOps
from torch import nn

from digitvision.ml.config import (
    ARTIFACT_FORMAT_VERSION,
    IMAGE_SIZE,
    INPUT_SHAPE,
    NUM_CLASSES,
)
from digitvision.ml.dataset import NormalizationStats
from digitvision.ml.inference import (
    DigitPredictor,
    PredictionResult,
)
from digitvision.ml.model import MNISTCNN
from digitvision.ml.preprocess import preprocess_image


class FixedLogitsModel(nn.Module):
    """Return predetermined logits for controlled inference tests."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()

        self.register_buffer("logits", logits)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits.unsqueeze(0).expand(
            images.size(0),
            -1,
        )


@pytest.fixture
def predictor(
    model_artifact_path: Path,
    device: torch.device,
) -> DigitPredictor:
    """Load a predictor from a temporary model artifact."""
    return DigitPredictor(
        model_path=model_artifact_path,
        device=device,
    )


@pytest.fixture
def fixed_logits() -> torch.Tensor:
    """Return logits with digit 7 as the predicted class."""
    logits = torch.zeros(NUM_CLASSES)

    logits[7] = 5.0

    return logits


@pytest.fixture
def controlled_predictor(
    predictor: DigitPredictor,
    fixed_logits: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> DigitPredictor:
    """Replace the CNN with a deterministic prediction model."""
    model = FixedLogitsModel(fixed_logits)

    model.to(predictor.device)
    model.eval()

    monkeypatch.setattr(
        predictor,
        "model",
        model,
    )

    return predictor


# Prediction result


def test_prediction_result_fields() -> None:
    """Store predicted digit, confidence and class probabilities."""
    probabilities = {digit: 0.0 for digit in range(NUM_CLASSES)}

    probabilities[7] = 1.0

    result = PredictionResult(
        digit=7,
        confidence=1.0,
        probabilities=probabilities,
    )

    assert result.digit == 7
    assert result.confidence == 1.0
    assert result.probabilities == probabilities


def test_prediction_result_is_frozen() -> None:
    """Prevent reassignment of prediction result fields."""
    result = PredictionResult(
        digit=7,
        confidence=1.0,
        probabilities={7: 1.0},
    )

    with pytest.raises(FrozenInstanceError):
        setattr(result, "digit", 3)  # noqa: B010

    with pytest.raises(FrozenInstanceError):
        setattr(result, "confidence", 0.5)  # noqa: B010


# Model artifact loading


def test_predictor_loads_model(
    predictor: DigitPredictor,
) -> None:
    """Reconstruct the CNN from its saved artifact."""
    assert isinstance(predictor.model, MNISTCNN)


def test_predictor_model_path(
    predictor: DigitPredictor,
    model_artifact_path: Path,
) -> None:
    """Preserve the path to the loaded artifact."""
    assert predictor.model_path == model_artifact_path


def test_predictor_accepts_string_path(
    model_artifact_path: Path,
) -> None:
    """Support string paths as well as Path objects."""
    predictor = DigitPredictor(
        model_path=str(model_artifact_path),
    )

    assert predictor.model_path == model_artifact_path


def test_predictor_defaults_to_cpu(
    model_artifact_path: Path,
) -> None:
    """Use CPU inference by default."""
    predictor = DigitPredictor(
        model_path=model_artifact_path,
    )

    assert predictor.device == torch.device("cpu")


def test_predictor_model_device(
    predictor: DigitPredictor,
    device: torch.device,
) -> None:
    """Place model parameters and buffers on the selected device."""
    assert all(parameter.device == device for parameter in predictor.model.parameters())

    assert all(buffer.device == device for buffer in predictor.model.buffers())


def test_predictor_model_is_in_eval_mode(
    predictor: DigitPredictor,
) -> None:
    """Disable training-specific behavior after loading."""
    assert all(not module.training for module in predictor.model.modules())


def test_predictor_restores_model_state(
    predictor: DigitPredictor,
    model: MNISTCNN,
) -> None:
    """Restore the exact parameters and buffers from the artifact."""
    expected_state = model.state_dict()
    actual_state = predictor.model.state_dict()

    assert actual_state.keys() == expected_state.keys()

    for name, tensor in actual_state.items():
        torch.testing.assert_close(
            tensor,
            expected_state[name],
            rtol=0.0,
            atol=0.0,
        )


def test_predictor_restores_model_outputs(
    predictor: DigitPredictor,
    model: MNISTCNN,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Reproduce the original model's outputs after loading."""
    images, _ = sample_batch

    model.eval()

    with torch.inference_mode():
        expected = model(images)
        actual = predictor.model(images)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=0.0,
    )


def test_predictor_restores_metadata(
    predictor: DigitPredictor,
) -> None:
    """Preserve model and experiment identity."""
    assert predictor.model_name == "MNISTCNN"
    assert predictor.experiment_name == "test_cnn"


def test_predictor_restores_preprocessing_config(
    predictor: DigitPredictor,
    normalization_stats: NormalizationStats,
) -> None:
    """Restore the normalization statistics used during training."""
    assert predictor.image_size == IMAGE_SIZE

    assert predictor.mean == pytest.approx(normalization_stats.mean)

    assert predictor.std == pytest.approx(normalization_stats.std)


def test_predictor_restores_class_labels(
    predictor: DigitPredictor,
) -> None:
    """Restore the complete digit class mapping."""
    assert predictor.class_labels == tuple(range(NUM_CLASSES))


# Prediction behavior


def test_predict_returns_prediction_result(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Return a structured prediction result."""
    result = predictor.predict(sample_image)

    assert isinstance(result, PredictionResult)


def test_predicted_digit_is_valid(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Predict a digit from the supported class labels."""
    result = predictor.predict(sample_image)

    assert isinstance(result.digit, int)
    assert result.digit in predictor.class_labels


def test_prediction_confidence_range(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Return a finite confidence between zero and one."""
    result = predictor.predict(sample_image)

    assert isinstance(result.confidence, float)
    assert math.isfinite(result.confidence)
    assert 0.0 <= result.confidence <= 1.0


def test_prediction_contains_all_probabilities(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Return a probability for every digit."""
    result = predictor.predict(sample_image)

    assert len(result.probabilities) == NUM_CLASSES

    assert set(result.probabilities) == set(range(NUM_CLASSES))


def test_prediction_probabilities_are_valid(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Return finite probabilities within the valid range."""
    result = predictor.predict(sample_image)

    assert all(
        isinstance(probability, float)
        and math.isfinite(probability)
        and 0.0 <= probability <= 1.0
        for probability in result.probabilities.values()
    )


def test_prediction_probabilities_sum_to_one(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Produce a valid softmax probability distribution."""
    result = predictor.predict(sample_image)

    assert sum(result.probabilities.values()) == pytest.approx(
        1.0,
        abs=1e-6,
    )


def test_prediction_confidence_matches_digit_probability(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Use the predicted digit's probability as confidence."""
    result = predictor.predict(sample_image)

    assert result.confidence == pytest.approx(result.probabilities[result.digit])


def test_prediction_selects_highest_probability(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Select the class with the highest probability."""
    result = predictor.predict(sample_image)

    assert result.confidence == pytest.approx(max(result.probabilities.values()))


def test_prediction_is_deterministic(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Return identical predictions for identical inputs."""
    first = predictor.predict(sample_image)
    second = predictor.predict(sample_image)

    assert first == second


def test_prediction_preserves_model_state(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Avoid modifying model parameters during inference."""
    original_state = {
        name: tensor.detach().clone()
        for name, tensor in predictor.model.state_dict().items()
    }

    predictor.predict(sample_image)

    for name, tensor in predictor.model.state_dict().items():
        torch.testing.assert_close(
            tensor,
            original_state[name],
            rtol=0.0,
            atol=0.0,
        )


def test_prediction_does_not_create_gradients(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Avoid gradient accumulation during inference."""
    predictor.model.zero_grad(set_to_none=True)

    predictor.predict(sample_image)

    assert all(parameter.grad is None for parameter in predictor.model.parameters())


def test_prediction_disables_gradient_tracking(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Disable autograd during the model forward pass."""
    gradient_states: list[bool] = []
    inference_states: list[bool] = []

    def record_execution_mode(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        gradient_states.append(torch.is_grad_enabled())
        inference_states.append(torch.is_inference_mode_enabled())

    handle = predictor.model.register_forward_pre_hook(record_execution_mode)

    try:
        predictor.predict(sample_image)
    finally:
        handle.remove()

    assert gradient_states == [False]
    assert inference_states == [True]


# Controlled predictions


def test_predict_known_digit(
    controlled_predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Predict the class associated with the highest known logit."""
    result = controlled_predictor.predict(sample_image)

    assert result.digit == 7


def test_predict_known_confidence(
    controlled_predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Calculate the expected softmax confidence."""
    result = controlled_predictor.predict(sample_image)

    expected = math.exp(5.0) / (math.exp(5.0) + NUM_CLASSES - 1)

    assert result.confidence == pytest.approx(expected)


def test_predict_known_probabilities(
    controlled_predictor: DigitPredictor,
    fixed_logits: torch.Tensor,
    sample_image: Image.Image,
) -> None:
    """Convert logits into the expected probability distribution."""
    result = controlled_predictor.predict(sample_image)

    expected = torch.softmax(
        fixed_logits,
        dim=0,
    ).tolist()

    for digit in range(NUM_CLASSES):
        assert result.probabilities[digit] == pytest.approx(expected[digit])


def test_predict_uses_class_label_mapping(
    controlled_predictor: DigitPredictor,
    sample_image: Image.Image,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map output indices to labels instead of assuming identity."""
    labels = tuple(reversed(range(NUM_CLASSES)))

    monkeypatch.setattr(
        controlled_predictor,
        "class_labels",
        labels,
    )

    result = controlled_predictor.predict(sample_image)

    assert result.digit == labels[7]
    assert result.digit == 2

    assert result.probabilities[2] == pytest.approx(result.confidence)


def test_predict_uniform_logits(
    predictor: DigitPredictor,
    sample_image: Image.Image,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle equal logits for every digit."""
    model = FixedLogitsModel(torch.zeros(NUM_CLASSES))

    model.to(predictor.device)
    model.eval()

    monkeypatch.setattr(
        predictor,
        "model",
        model,
    )

    result = predictor.predict(sample_image)

    assert result.digit == predictor.class_labels[0]

    assert result.confidence == pytest.approx(1.0 / NUM_CLASSES)

    for probability in result.probabilities.values():
        assert probability == pytest.approx(1.0 / NUM_CLASSES)


# Preprocessing integration


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_predict_supports_image_modes(
    predictor: DigitPredictor,
    sample_image: Image.Image,
    mode: str,
) -> None:
    """Accept grayscale, RGB and RGBA images."""
    image = sample_image.convert(mode)

    result = predictor.predict(image)

    assert isinstance(result, PredictionResult)
    assert result.digit in predictor.class_labels


@pytest.mark.parametrize(
    "size",
    [
        (28, 28),
        (64, 64),
        (200, 200),
        (400, 300),
    ],
)
def test_predict_supports_image_sizes(
    predictor: DigitPredictor,
    sample_image: Image.Image,
    size: tuple[int, int],
) -> None:
    """Accept input images with different dimensions."""
    image = sample_image.resize(size)

    result = predictor.predict(image)

    assert isinstance(result, PredictionResult)
    assert result.digit in predictor.class_labels


def test_predict_supports_inverted_images(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Produce equivalent predictions for opposite image polarities."""
    inverted_image = ImageOps.invert(sample_image)

    original = predictor.predict(sample_image)
    inverted = predictor.predict(inverted_image)

    assert original.digit == inverted.digit

    assert original.confidence == pytest.approx(inverted.confidence)

    assert original.probabilities == pytest.approx(inverted.probabilities)


def test_predict_passes_correct_tensor_to_model(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Pass a normalized, batched tensor to the CNN."""
    captured_inputs: list[torch.Tensor] = []

    def capture_input(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        captured_inputs.append(inputs[0].detach().clone())

    handle = predictor.model.register_forward_pre_hook(capture_input)

    try:
        predictor.predict(sample_image)
    finally:
        handle.remove()

    assert len(captured_inputs) == 1

    tensor = captured_inputs[0]

    assert tensor.shape == (1, *INPUT_SHAPE)
    assert tensor.dtype == torch.float32
    assert tensor.device == predictor.device
    assert torch.isfinite(tensor).all().item()

    expected = preprocess_image(
        sample_image,
        mean=predictor.mean,
        std=predictor.std,
        image_size=predictor.image_size,
    ).to(predictor.device)

    torch.testing.assert_close(
        tensor,
        expected,
    )


def test_predict_does_not_modify_input_image(
    predictor: DigitPredictor,
    sample_image: Image.Image,
) -> None:
    """Preserve the original input image."""
    original_bytes = sample_image.tobytes()
    original_size = sample_image.size
    original_mode = sample_image.mode

    predictor.predict(sample_image)

    assert sample_image.tobytes() == original_bytes
    assert sample_image.size == original_size
    assert sample_image.mode == original_mode


# Invalid input images


def test_predict_rejects_blank_image(
    predictor: DigitPredictor,
    blank_image: Image.Image,
) -> None:
    """Reject an image without a visible digit."""
    with pytest.raises(ValueError, match="No digit detected"):
        predictor.predict(blank_image)


@pytest.mark.parametrize("color", [0, 255])
def test_predict_rejects_uniform_images(
    predictor: DigitPredictor,
    color: int,
) -> None:
    """Reject completely black and completely white images."""
    image = Image.new(
        mode="L",
        size=(100, 100),
        color=color,
    )

    with pytest.raises(ValueError, match="No digit detected"):
        predictor.predict(image)


# Invalid model artifacts


def test_predictor_rejects_missing_artifact(
    tmp_path: Path,
) -> None:
    """Reject a nonexistent model artifact."""
    missing_path = tmp_path / "missing_model.pth"

    with pytest.raises(FileNotFoundError):
        DigitPredictor(model_path=missing_path)


def test_predictor_rejects_unsupported_format_version(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject unsupported artifact format versions."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    artifact["format_version"] = ARTIFACT_FORMAT_VERSION + 1

    invalid_path = tmp_path / "invalid_version.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(ValueError, match="format"):
        DigitPredictor(model_path=invalid_path)


def test_predictor_rejects_unsupported_architecture(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject unsupported model architectures."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    artifact["model_name"] = "UnsupportedModel"

    invalid_path = tmp_path / "invalid_architecture.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(ValueError, match="architecture"):
        DigitPredictor(model_path=invalid_path)


def test_predictor_rejects_nonsquare_image_config(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject unsupported rectangular preprocessing dimensions."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    artifact["preprocessing_config"]["image_size"] = [
        28,
        32,
    ]

    invalid_path = tmp_path / "invalid_image_size.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(ValueError, match="square"):
        DigitPredictor(model_path=invalid_path)


def test_predictor_rejects_unsupported_channels(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject preprocessing configurations with multiple channels."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    artifact["preprocessing_config"]["num_channels"] = 3

    invalid_path = tmp_path / "invalid_channels.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(ValueError, match="single-channel"):
        DigitPredictor(model_path=invalid_path)


def test_predictor_rejects_invalid_class_label_count(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject class mappings that do not match the output size."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    artifact["class_labels"] = [0, 1, 2]

    invalid_path = tmp_path / "invalid_labels.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(ValueError, match="Class label count"):
        DigitPredictor(model_path=invalid_path)


def test_predictor_rejects_missing_model_weights(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject incomplete model state dictionaries."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = artifact["model_state_dict"]

    first_key = next(iter(state_dict))

    del state_dict[first_key]

    invalid_path = tmp_path / "missing_weights.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(RuntimeError, match="Missing key"):
        DigitPredictor(model_path=invalid_path)


def test_predictor_rejects_incompatible_weight_shape(
    model_artifact_path: Path,
    tmp_path: Path,
) -> None:
    """Reject weights incompatible with the saved architecture."""
    artifact = torch.load(
        model_artifact_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = artifact["model_state_dict"]

    first_key = next(iter(state_dict))

    state_dict[first_key] = torch.zeros(1)

    invalid_path = tmp_path / "invalid_weights.pth"

    torch.save(artifact, invalid_path)

    with pytest.raises(RuntimeError, match="size mismatch"):
        DigitPredictor(model_path=invalid_path)
