"""Tests for backend API routes."""

from dataclasses import replace
from io import BytesIO

import pytest
from fastapi import FastAPI, status
from fastapi.testclient import TestClient
from PIL import Image

from digitvision.backend.config import API_PREFIX, BackendConfig
from digitvision.backend.main import create_app
from digitvision.backend.schemas.prediction import (
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from digitvision.backend.services.predictor import PredictionService
from digitvision.ml.config import INPUT_SHAPE, NUM_CLASSES

MODEL_URL = f"{API_PREFIX}/model"
PREDICT_URL = f"{API_PREFIX}/predict"


class TestHealthEndpoint:
    """Test application health and model readiness."""

    def test_healthy_application(self, client: TestClient) -> None:
        response = client.get("/health")

        assert response.status_code == status.HTTP_200_OK

        health = HealthResponse.model_validate(response.json())

        assert health.status == "ok"
        assert health.model_loaded is True

    def test_unavailable_service(self, app: FastAPI) -> None:
        with TestClient(app) as client:
            service = app.state.prediction_service
            del app.state.prediction_service

            try:
                response = client.get("/health")

                assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

                health = HealthResponse.model_validate(response.json())

                assert health.status == "unavailable"
                assert health.model_loaded is False
            finally:
                app.state.prediction_service = service


class TestModelEndpoint:
    """Test the model information endpoint."""

    def test_model_information(self, client: TestClient) -> None:
        response = client.get(MODEL_URL)

        assert response.status_code == status.HTTP_200_OK

        model_info = ModelInfoResponse.model_validate(response.json())

        assert model_info.model_name == "MNISTCNN"
        assert model_info.experiment_name == "test_cnn"
        assert model_info.device == "cpu"
        assert model_info.input_shape == INPUT_SHAPE
        assert model_info.num_classes == NUM_CLASSES
        assert model_info.class_labels == list(range(NUM_CLASSES))
        assert model_info.total_parameters > 0

    def test_model_parameter_count(
        self,
        client: TestClient,
        prediction_service: PredictionService,
    ) -> None:
        response = client.get(MODEL_URL)

        assert response.status_code == status.HTTP_200_OK

        expected_parameters: int = sum(
            parameter.numel()
            for parameter in prediction_service.predictor.model.parameters()
        )

        assert response.json()["total_parameters"] == expected_parameters

    def test_model_service_unavailable(self, app: FastAPI) -> None:
        with TestClient(app) as client:
            service = app.state.prediction_service
            del app.state.prediction_service

            try:
                response = client.get(MODEL_URL)

                assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
                assert response.json()["detail"] == "Prediction service is unavailable."
            finally:
                app.state.prediction_service = service


class TestPredictionEndpoint:
    """Test successful prediction requests."""

    def test_valid_prediction(
        self,
        client: TestClient,
        image_bytes: bytes,
    ) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("digit.png", image_bytes, "image/png")},
        )

        assert response.status_code == status.HTTP_200_OK

        prediction = PredictionResponse.model_validate(response.json())

        assert 0 <= prediction.digit < NUM_CLASSES
        assert 0.0 <= prediction.confidence <= 1.0

    def test_prediction_probabilities(
        self,
        client: TestClient,
        image_bytes: bytes,
    ) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("digit.png", image_bytes, "image/png")},
        )

        assert response.status_code == status.HTTP_200_OK

        prediction = PredictionResponse.model_validate(response.json())

        assert set(prediction.probabilities) == set(range(NUM_CLASSES))
        assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
        assert prediction.confidence == pytest.approx(
            prediction.probabilities[prediction.digit]
        )

    def test_probability_json_keys(
        self,
        client: TestClient,
        image_bytes: bytes,
    ) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("digit.png", image_bytes, "image/png")},
        )

        assert response.status_code == status.HTTP_200_OK

        probabilities = response.json()["probabilities"]

        assert set(probabilities) == {str(digit) for digit in range(NUM_CLASSES)}

    @pytest.mark.parametrize(
        ("image_format", "extension", "content_type"),
        [
            ("PNG", "png", "image/png"),
            ("JPEG", "jpg", "image/jpeg"),
            ("WEBP", "webp", "image/webp"),
        ],
    )
    def test_supported_formats(
        self,
        client: TestClient,
        sample_image: Image.Image,
        image_format: str,
        extension: str,
        content_type: str,
    ) -> None:
        with BytesIO() as buffer:
            sample_image.save(buffer, format=image_format)

            response = client.post(
                PREDICT_URL,
                files={
                    "file": (
                        f"digit.{extension}",
                        buffer.getvalue(),
                        content_type,
                    )
                },
            )

        assert response.status_code == status.HTTP_200_OK

    def test_repeated_predictions(
        self,
        client: TestClient,
        image_bytes: bytes,
    ) -> None:
        files = {"file": ("digit.png", image_bytes, "image/png")}

        first = client.post(PREDICT_URL, files=files)
        second = client.post(PREDICT_URL, files=files)

        assert first.status_code == status.HTTP_200_OK
        assert second.status_code == status.HTTP_200_OK

        first_prediction = PredictionResponse.model_validate(first.json())
        second_prediction = PredictionResponse.model_validate(second.json())

        assert first_prediction.digit == second_prediction.digit
        assert first_prediction.confidence == pytest.approx(
            second_prediction.confidence
        )
        assert first_prediction.probabilities == pytest.approx(
            second_prediction.probabilities
        )


class TestPredictionErrors:
    """Test invalid prediction requests."""

    def test_missing_file(self, client: TestClient) -> None:
        response = client.post(PREDICT_URL)

        assert response.status_code == 422

    def test_incorrect_file_field(
        self,
        client: TestClient,
        image_bytes: bytes,
    ) -> None:
        response = client.post(
            PREDICT_URL,
            files={"image": ("digit.png", image_bytes, "image/png")},
        )

        assert response.status_code == 422

    def test_empty_file(self, client: TestClient) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("empty.png", b"", "image/png")},
        )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert "Uploaded file is empty" in response.json()["detail"]

    def test_invalid_image(self, client: TestClient) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("invalid.png", b"not an image", "image/png")},
        )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert "not a valid image" in response.json()["detail"]

    def test_truncated_image(
        self,
        client: TestClient,
        image_bytes: bytes,
    ) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("digit.png", image_bytes[:20], "image/png")},
        )

        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_unsupported_format(
        self,
        client: TestClient,
        sample_image: Image.Image,
    ) -> None:
        with BytesIO() as buffer:
            sample_image.save(buffer, format="BMP")

            response = client.post(
                PREDICT_URL,
                files={
                    "file": (
                        "digit.bmp",
                        buffer.getvalue(),
                        "image/bmp",
                    )
                },
            )

        assert response.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        assert "Unsupported image format" in response.json()["detail"]

    def test_blank_image(
        self,
        client: TestClient,
        blank_image_bytes: bytes,
    ) -> None:
        response = client.post(
            PREDICT_URL,
            files={"file": ("blank.png", blank_image_bytes, "image/png")},
        )

        assert response.status_code == 422
        assert "No digit detected" in response.json()["detail"]

    def test_upload_size_exceeded(
        self,
        backend_config: BackendConfig,
        image_bytes: bytes,
    ) -> None:
        config = replace(
            backend_config,
            max_upload_size=len(image_bytes) - 1,
        )

        with TestClient(create_app(config)) as client:
            response = client.post(
                PREDICT_URL,
                files={"file": ("digit.png", image_bytes, "image/png")},
            )

        assert response.status_code == 413
        assert "maximum allowed size" in response.json()["detail"]

    def test_image_pixel_limit_exceeded(
        self,
        backend_config: BackendConfig,
        sample_image: Image.Image,
        image_bytes: bytes,
    ) -> None:
        config = replace(
            backend_config,
            max_image_pixels=(sample_image.width * sample_image.height - 1),
        )

        with TestClient(create_app(config)) as client:
            response = client.post(
                PREDICT_URL,
                files={"file": ("digit.png", image_bytes, "image/png")},
            )

        assert response.status_code == 413
        assert "maximum allowed pixel count" in response.json()["detail"]

    def test_prediction_service_unavailable(
        self,
        app: FastAPI,
        image_bytes: bytes,
    ) -> None:
        with TestClient(app) as client:
            service = app.state.prediction_service
            del app.state.prediction_service

            try:
                response = client.post(
                    PREDICT_URL,
                    files={"file": ("digit.png", image_bytes, "image/png")},
                )

                assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
                assert response.json()["detail"] == "Prediction service is unavailable."
            finally:
                app.state.prediction_service = service


class TestRouting:
    """Test general HTTP routing behavior."""

    def test_unknown_endpoint(self, client: TestClient) -> None:
        response = client.get("/unknown")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_invalid_prediction_method(self, client: TestClient) -> None:
        response = client.get(PREDICT_URL)

        assert response.status_code == status.HTTP_405_METHOD_NOT_ALLOWED

    def test_invalid_model_method(self, client: TestClient) -> None:
        response = client.post(MODEL_URL)

        assert response.status_code == status.HTTP_405_METHOD_NOT_ALLOWED
