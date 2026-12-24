"""Tests for the FastAPI application."""

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import FastAPI, status
from fastapi.testclient import TestClient

from digitvision.backend.config import (
    API_DESCRIPTION,
    API_PREFIX,
    API_TITLE,
    API_VERSION,
    BackendConfig,
)
from digitvision.backend.main import create_app
from digitvision.backend.services.predictor import PredictionService


class TestApplicationFactory:
    """Test application creation and configuration."""

    def test_create_app(
        self,
        backend_config: BackendConfig,
    ) -> None:
        app = create_app(backend_config)

        assert isinstance(app, FastAPI)

    def test_default_configuration(self) -> None:
        app = create_app()

        assert isinstance(app, FastAPI)

    def test_application_metadata(self, app: FastAPI) -> None:
        assert app.title == API_TITLE
        assert app.description == API_DESCRIPTION
        assert app.version == API_VERSION

    def test_independent_application_instances(
        self,
        backend_config: BackendConfig,
    ) -> None:
        first = create_app(backend_config)
        second = create_app(backend_config)

        assert first is not second
        assert first.state is not second.state

    def test_application_creation_does_not_load_model(
        self,
        app: FastAPI,
    ) -> None:
        assert not hasattr(app.state, "prediction_service")


class TestApplicationLifespan:
    """Test startup, shutdown and model lifecycle."""

    def test_model_loaded_on_startup(self, app: FastAPI) -> None:
        with TestClient(app):
            service = app.state.prediction_service

            assert isinstance(service, PredictionService)
            assert service.predictor.device.type == "cpu"
            assert not service.predictor.model.training

    def test_service_removed_on_shutdown(self, app: FastAPI) -> None:
        with TestClient(app):
            assert hasattr(app.state, "prediction_service")

        assert not hasattr(app.state, "prediction_service")

    def test_service_reused_across_requests(
        self,
        app: FastAPI,
        image_bytes: bytes,
    ) -> None:
        with TestClient(app) as client:
            initial_service = app.state.prediction_service

            health_response = client.get("/health")
            model_response = client.get(f"{API_PREFIX}/model")
            prediction_response = client.post(
                f"{API_PREFIX}/predict",
                files={"file": ("digit.png", image_bytes, "image/png")},
            )

            assert health_response.status_code == status.HTTP_200_OK
            assert model_response.status_code == status.HTTP_200_OK
            assert prediction_response.status_code == status.HTTP_200_OK
            assert app.state.prediction_service is initial_service

    def test_service_reinitialized_on_restart(
        self,
        app: FastAPI,
    ) -> None:
        with TestClient(app):
            first_service = app.state.prediction_service

        with TestClient(app):
            second_service = app.state.prediction_service

        assert first_service is not second_service

    def test_startup_with_missing_model(
        self,
        backend_config: BackendConfig,
        tmp_path: Path,
    ) -> None:
        config = replace(
            backend_config,
            model_path=tmp_path / "missing_model.pth",
        )
        app = create_app(config)

        with pytest.raises(FileNotFoundError), TestClient(app):
            pytest.fail("Application startup should have failed.")

        assert not hasattr(app.state, "prediction_service")


class TestCORS:
    """Test cross-origin resource sharing."""

    def test_allowed_origin(self, client: TestClient) -> None:
        origin = "http://localhost:5173"

        response = client.get(
            "/health",
            headers={"Origin": origin},
        )

        assert response.status_code == status.HTTP_200_OK
        assert response.headers["access-control-allow-origin"] == origin

    def test_disallowed_origin(self, client: TestClient) -> None:
        response = client.get(
            "/health",
            headers={"Origin": "https://untrusted.example.com"},
        )

        assert response.status_code == status.HTTP_200_OK
        assert "access-control-allow-origin" not in response.headers

    def test_allowed_preflight_request(
        self,
        client: TestClient,
    ) -> None:
        origin = "http://localhost:5173"

        response = client.options(
            f"{API_PREFIX}/predict",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

        assert response.status_code == status.HTTP_200_OK
        assert response.headers["access-control-allow-origin"] == origin
        assert "POST" in response.headers["access-control-allow-methods"]
        assert "content-type" in response.headers["access-control-allow-headers"]

    def test_disallowed_preflight_origin(
        self,
        client: TestClient,
    ) -> None:
        response = client.options(
            f"{API_PREFIX}/predict",
            headers={
                "Origin": "https://untrusted.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert "access-control-allow-origin" not in response.headers

    def test_disallowed_preflight_method(
        self,
        client: TestClient,
    ) -> None:
        response = client.options(
            f"{API_PREFIX}/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "DELETE",
            },
        )

        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_credentials_not_enabled(
        self,
        client: TestClient,
    ) -> None:
        response = client.get(
            "/health",
            headers={"Origin": "http://localhost:5173"},
        )

        assert "access-control-allow-credentials" not in response.headers

    def test_request_without_origin(
        self,
        client: TestClient,
    ) -> None:
        response = client.get("/health")

        assert response.status_code == status.HTTP_200_OK
        assert "access-control-allow-origin" not in response.headers


class TestAPIDocumentation:
    """Test OpenAPI schema and documentation endpoints."""

    def test_swagger_ui(self, client: TestClient) -> None:
        response = client.get("/docs")

        assert response.status_code == status.HTTP_200_OK
        assert "Swagger UI" in response.text

    def test_redoc(self, client: TestClient) -> None:
        response = client.get("/redoc")

        assert response.status_code == status.HTTP_200_OK
        assert "ReDoc" in response.text

    def test_openapi_schema(self, client: TestClient) -> None:
        response = client.get("/openapi.json")

        assert response.status_code == status.HTTP_200_OK

        schema = response.json()

        assert schema["info"]["title"] == API_TITLE
        assert schema["info"]["version"] == API_VERSION

    def test_openapi_registered_routes(
        self,
        client: TestClient,
    ) -> None:
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]

        assert "get" in paths["/health"]
        assert "get" in paths[f"{API_PREFIX}/model"]
        assert "post" in paths[f"{API_PREFIX}/predict"]

    def test_openapi_prediction_content_type(
        self,
        client: TestClient,
    ) -> None:
        schema = client.get("/openapi.json").json()

        content = schema["paths"][f"{API_PREFIX}/predict"]["post"]["requestBody"][
            "content"
        ]

        assert "multipart/form-data" in content

    def test_openapi_response_schemas(
        self,
        client: TestClient,
    ) -> None:
        schema = client.get("/openapi.json").json()
        schemas = schema["components"]["schemas"]

        assert "HealthResponse" in schemas
        assert "ModelInfoResponse" in schemas
        assert "PredictionResponse" in schemas
