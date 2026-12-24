"""Tests for backend response schemas."""

import pytest
from pydantic import ValidationError

from digitvision.backend.schemas.prediction import (
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from digitvision.ml.config import INPUT_SHAPE, NUM_CLASSES


@pytest.fixture
def valid_probabilities() -> dict[int, float]:
    return {digit: 0.91 if digit == 7 else 0.01 for digit in range(NUM_CLASSES)}


class TestHealthResponse:
    """Test health response validation."""

    def test_healthy_response(self) -> None:
        response = HealthResponse(
            status="ok",
            model_loaded=True,
        )

        assert response.status == "ok"
        assert response.model_loaded is True

    def test_unavailable_response(self) -> None:
        response = HealthResponse(
            status="unavailable",
            model_loaded=False,
        )

        assert response.status == "unavailable"
        assert response.model_loaded is False

    def test_invalid_status(self) -> None:
        with pytest.raises(ValidationError):
            HealthResponse.model_validate(
                {
                    "status": "invalid",
                    "model_loaded": False,
                }
            )


class TestModelInfoResponse:
    """Test model information response validation."""

    @pytest.fixture
    def valid_model_info(self) -> dict[str, object]:
        return {
            "model_name": "MNISTCNN",
            "experiment_name": "test_cnn",
            "device": "cpu",
            "input_shape": INPUT_SHAPE,
            "num_classes": NUM_CLASSES,
            "class_labels": list(range(NUM_CLASSES)),
            "total_parameters": 1000,
        }

    def test_valid_model_info(
        self,
        valid_model_info: dict[str, object],
    ) -> None:
        response = ModelInfoResponse.model_validate(valid_model_info)

        assert response.model_name == "MNISTCNN"
        assert response.experiment_name == "test_cnn"
        assert response.device == "cpu"
        assert response.input_shape == INPUT_SHAPE
        assert response.num_classes == NUM_CLASSES
        assert response.class_labels == list(range(NUM_CLASSES))
        assert response.total_parameters == 1000

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("num_classes", 0),
            ("num_classes", -1),
            ("total_parameters", 0),
            ("total_parameters", -100),
            ("class_labels", [-1, 0, 1]),
            ("class_labels", [0, 1, 10]),
            ("input_shape", (28, 28)),
            ("input_shape", (1, 1, 28, 28)),
        ],
    )
    def test_invalid_model_info(
        self,
        valid_model_info: dict[str, object],
        field: str,
        value: object,
    ) -> None:
        valid_model_info[field] = value

        with pytest.raises(ValidationError):
            ModelInfoResponse.model_validate(valid_model_info)


class TestPredictionResponse:
    """Test prediction response validation."""

    def test_valid_prediction(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        response = PredictionResponse(
            digit=7,
            confidence=0.91,
            probabilities=valid_probabilities,
        )

        assert response.digit == 7
        assert response.confidence == pytest.approx(0.91)
        assert response.probabilities == valid_probabilities

    @pytest.mark.parametrize("digit", [-1, 10, 100])
    def test_invalid_digit(
        self,
        digit: int,
        valid_probabilities: dict[int, float],
    ) -> None:
        with pytest.raises(ValidationError):
            PredictionResponse.model_validate(
                {
                    "digit": digit,
                    "confidence": 0.91,
                    "probabilities": valid_probabilities,
                }
            )

    @pytest.mark.parametrize(
        "confidence",
        [-0.1, 1.1, float("nan"), float("inf")],
    )
    def test_invalid_confidence(
        self,
        confidence: float,
        valid_probabilities: dict[int, float],
    ) -> None:
        with pytest.raises(ValidationError):
            PredictionResponse.model_validate(
                {
                    "digit": 7,
                    "confidence": confidence,
                    "probabilities": valid_probabilities,
                }
            )

    @pytest.mark.parametrize(
        "probability",
        [-0.1, 1.1, float("nan"), float("inf")],
    )
    def test_invalid_probability(
        self,
        probability: float,
        valid_probabilities: dict[int, float],
    ) -> None:
        valid_probabilities[0] = probability

        with pytest.raises(ValidationError):
            PredictionResponse.model_validate(
                {
                    "digit": 7,
                    "confidence": 0.91,
                    "probabilities": valid_probabilities,
                }
            )

    def test_missing_digit_probability(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        del valid_probabilities[0]

        with pytest.raises(
            ValidationError,
            match="Probabilities must contain all digit classes",
        ):
            PredictionResponse(
                digit=7,
                confidence=0.91,
                probabilities=valid_probabilities,
            )

    def test_extra_digit_probability(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        valid_probabilities[10] = 0.0

        with pytest.raises(ValidationError):
            PredictionResponse.model_validate(
                {
                    "digit": 7,
                    "confidence": 0.91,
                    "probabilities": valid_probabilities,
                }
            )

    def test_empty_probabilities(self) -> None:
        with pytest.raises(
            ValidationError,
            match="Probabilities must contain all digit classes",
        ):
            PredictionResponse(
                digit=7,
                confidence=0.91,
                probabilities={},
            )

    def test_invalid_probability_sum(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        valid_probabilities[0] = 0.05

        with pytest.raises(
            ValidationError,
            match="Probabilities must sum to 1",
        ):
            PredictionResponse(
                digit=7,
                confidence=0.91,
                probabilities=valid_probabilities,
            )

    def test_confidence_mismatch(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        with pytest.raises(
            ValidationError,
            match="Confidence must match",
        ):
            PredictionResponse(
                digit=7,
                confidence=0.8,
                probabilities=valid_probabilities,
            )

    def test_prediction_is_not_highest_probability(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        with pytest.raises(
            ValidationError,
            match="Predicted digit must have the highest probability",
        ):
            PredictionResponse(
                digit=0,
                confidence=0.01,
                probabilities=valid_probabilities,
            )

    def test_tied_highest_probabilities(self) -> None:
        probabilities = dict.fromkeys(range(NUM_CLASSES), 0.0)
        probabilities[3] = 0.5
        probabilities[7] = 0.5

        response = PredictionResponse(
            digit=3,
            confidence=0.5,
            probabilities=probabilities,
        )

        assert response.digit == 3
        assert response.confidence == pytest.approx(0.5)

    def test_perfect_confidence(self) -> None:
        probabilities = dict.fromkeys(range(NUM_CLASSES), 0.0)
        probabilities[7] = 1.0

        response = PredictionResponse(
            digit=7,
            confidence=1.0,
            probabilities=probabilities,
        )

        assert response.confidence == pytest.approx(1.0)

    def test_json_serialization(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        response = PredictionResponse(
            digit=7,
            confidence=0.91,
            probabilities=valid_probabilities,
        )

        serialized = response.model_dump(mode="json")

        assert serialized["digit"] == 7
        assert serialized["confidence"] == pytest.approx(0.91)
        assert serialized["probabilities"] == {
            str(digit): probability
            for digit, probability in valid_probabilities.items()
        }

    def test_json_round_trip(
        self,
        valid_probabilities: dict[int, float],
    ) -> None:
        response = PredictionResponse(
            digit=7,
            confidence=0.91,
            probabilities=valid_probabilities,
        )

        restored = PredictionResponse.model_validate_json(response.model_dump_json())

        assert restored == response
