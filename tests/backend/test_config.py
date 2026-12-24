"""Tests for backend configuration."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from digitvision.backend.config import (
    ALLOWED_IMAGE_FORMATS,
    API_DESCRIPTION,
    API_PREFIX,
    API_TITLE,
    API_VERSION,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_SIZE,
    BackendConfig,
    get_allowed_origins,
)
from digitvision.ml.config import (
    DEFAULT_INFERENCE_DEVICE,
    MODEL_PATH,
    PROJECT_ROOT,
)


class TestAPIConstants:
    """Test API configuration constants."""

    def test_api_title(self) -> None:
        assert API_TITLE == "DigitVision API"

    def test_api_description(self) -> None:
        assert API_DESCRIPTION.strip()

    def test_api_version(self) -> None:
        assert API_VERSION == "0.1.0"

    def test_api_prefix(self) -> None:
        assert API_PREFIX == "/api/v1"

    def test_max_upload_size(self) -> None:
        assert MAX_UPLOAD_SIZE == 5 * 1024 * 1024

    def test_max_image_pixels(self) -> None:
        assert MAX_IMAGE_PIXELS == 4096 * 4096

    def test_allowed_image_formats(self) -> None:
        assert frozenset({"PNG", "JPEG", "WEBP"}) == ALLOWED_IMAGE_FORMATS


class TestAllowedOrigins:
    """Test CORS origin configuration."""

    def test_default_origins(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv(
            "DIGITVISION_ALLOWED_ORIGINS",
            raising=False,
        )

        assert get_allowed_origins() == (
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        )

    def test_custom_origins(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "DIGITVISION_ALLOWED_ORIGINS",
            "https://example.com,https://app.example.com",
        )

        assert get_allowed_origins() == (
            "https://example.com",
            "https://app.example.com",
        )

    def test_origins_strip_whitespace(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "DIGITVISION_ALLOWED_ORIGINS",
            " https://example.com , , https://app.example.com ",
        )

        assert get_allowed_origins() == (
            "https://example.com",
            "https://app.example.com",
        )

    def test_empty_origins(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "DIGITVISION_ALLOWED_ORIGINS",
            "",
        )

        assert get_allowed_origins() == ()


class TestBackendConfig:
    """Test backend configuration behavior."""

    def test_default_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for variable in (
            "DIGITVISION_MODEL_PATH",
            "DIGITVISION_DEVICE",
            "DIGITVISION_ALLOWED_ORIGINS",
        ):
            monkeypatch.delenv(variable, raising=False)

        config = BackendConfig()

        assert config.model_path == MODEL_PATH
        assert config.device == DEFAULT_INFERENCE_DEVICE
        assert config.max_upload_size == MAX_UPLOAD_SIZE
        assert config.max_image_pixels == MAX_IMAGE_PIXELS
        assert config.allowed_image_formats == ALLOWED_IMAGE_FORMATS
        assert config.allowed_origins == (
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        )

    def test_environment_overrides(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        model_path = tmp_path / "custom_model.pth"

        monkeypatch.setenv(
            "DIGITVISION_MODEL_PATH",
            str(model_path),
        )
        monkeypatch.setenv("DIGITVISION_DEVICE", "cuda")
        monkeypatch.setenv(
            "DIGITVISION_ALLOWED_ORIGINS",
            "https://example.com",
        )

        config = BackendConfig()

        assert config.model_path == model_path
        assert config.device == "cuda"
        assert config.allowed_origins == ("https://example.com",)

    def test_explicit_configuration(
        self,
        tmp_path: Path,
    ) -> None:
        model_path = tmp_path / "custom_model.pth"

        config = BackendConfig(
            model_path=model_path,
            device="cpu",
            max_upload_size=1024,
            max_image_pixels=4096,
            allowed_image_formats=frozenset({"PNG"}),
            allowed_origins=("https://example.com",),
        )

        assert config.model_path == model_path
        assert config.device == "cpu"
        assert config.max_upload_size == 1024
        assert config.max_image_pixels == 4096
        assert config.allowed_image_formats == frozenset({"PNG"})
        assert config.allowed_origins == ("https://example.com",)

    def test_relative_model_path(self) -> None:
        relative_path = Path("models/saved/custom.pth")

        config = BackendConfig(model_path=relative_path)

        assert config.model_path == PROJECT_ROOT / relative_path

    def test_absolute_model_path(
        self,
        tmp_path: Path,
    ) -> None:
        model_path = tmp_path / "model.pth"

        config = BackendConfig(model_path=model_path)

        assert config.model_path == model_path

    def test_frozen_config(
        self,
        backend_config: BackendConfig,
    ) -> None:
        with pytest.raises(FrozenInstanceError):
            backend_config.device = "cuda"  # pyrefly: ignore [read-only]


class TestBackendConfigValidation:
    """Test rejection of invalid configuration values."""

    @pytest.mark.parametrize("size", [0, -1, -1024])
    def test_invalid_upload_size(self, size: int) -> None:
        with pytest.raises(
            ValueError,
            match="Maximum upload size must be positive",
        ):
            BackendConfig(max_upload_size=size)

    @pytest.mark.parametrize("pixels", [0, -1, -4096])
    def test_invalid_image_pixels(self, pixels: int) -> None:
        with pytest.raises(
            ValueError,
            match="Maximum image pixels must be positive",
        ):
            BackendConfig(max_image_pixels=pixels)

    def test_empty_image_formats(self) -> None:
        with pytest.raises(
            ValueError,
            match="At least one image format must be allowed",
        ):
            BackendConfig(allowed_image_formats=frozenset())

    @pytest.mark.parametrize("device", ["", " ", "\t", "\n"])
    def test_empty_device(self, device: str) -> None:
        with pytest.raises(
            ValueError,
            match="Inference device must not be empty",
        ):
            BackendConfig(device=device)
