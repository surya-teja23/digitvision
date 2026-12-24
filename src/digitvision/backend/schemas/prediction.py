"""Response schemas for the DigitVision API."""

import math
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from digitvision.ml.config import NUM_CLASSES

Digit = Annotated[int, Field(ge=0, lt=NUM_CLASSES)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class HealthResponse(BaseModel):
    """Application health and model readiness."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Information about the loaded recognition model."""

    model_name: str
    experiment_name: str
    device: str
    input_shape: tuple[int, int, int]
    num_classes: int = Field(gt=0)
    class_labels: list[Digit]
    total_parameters: int = Field(gt=0)


class PredictionResponse(BaseModel):
    """Handwritten digit prediction and class probabilities."""

    digit: Digit
    confidence: Probability
    probabilities: dict[Digit, Probability]

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(
        cls,
        value: dict[int, float],
    ) -> dict[int, float]:
        if set(value) != set(range(NUM_CLASSES)):
            raise ValueError("Probabilities must contain all digit classes.")

        if not math.isclose(
            sum(value.values()),
            1.0,
            abs_tol=1e-6,
        ):
            raise ValueError("Probabilities must sum to 1.")

        return value

    @model_validator(mode="after")
    def validate_prediction(self) -> Self:
        predicted_probability = self.probabilities[self.digit]

        if not math.isclose(
            self.confidence,
            predicted_probability,
            abs_tol=1e-6,
        ):
            raise ValueError("Confidence must match the predicted digit's probability.")

        if predicted_probability < max(self.probabilities.values()):
            raise ValueError("Predicted digit must have the highest probability.")

        return self
