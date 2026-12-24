"""Tests for the backend prediction service."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from digitvision.backend.config import BackendConfig
from digitvision.backend.services.predictor import (
    ImageTooLargeError,
    InvalidImageError,
    NoDigitDetectedError,
    PredictionService,
    PredictionServiceError,
    UnsupportedImageFormatError,
)
from digitvision.ml.config import NUM_CLASSES
from digitvision.ml.inference import PredictionResult


class TestPredictionServiceErrors:
    """Test the service exception hierarchy."""

    @pytest.mark.parametrize(
        "exception",
        [
            InvalidImageError,
            ImageTooLargeError,
            UnsupportedImageFormatError,
            NoDigitDetectedError,
        ],
    )
    def test_exception_hierarchy(
        self,
        exception: type[Exception],
    ) -> None:
        assert issubclass(exception, PredictionServiceError)


class TestPredictionServiceInitialization:
    """Test prediction service initialization."""

    def test_service_initialization(
        self,
        prediction_service: PredictionService,
        backend_config: BackendConfig,
    ) -> None:
        assert prediction_service.config == backend_config
        assert prediction_service.predictor.device.type == "cpu"
        assert prediction_service.predictor.model_name == "MNISTCNN"

    def test_model_is_in_eval_mode(
        self,
        prediction_service: PredictionService,
    ) -> None:
        assert not prediction_service.predictor.model.training

    def test_missing_model(
        self,
        backend_config: BackendConfig,
        tmp_path: Path,
    ) -> None:
        config = replace(
            backend_config,
            model_path=tmp_path / "missing_model.pth",
        )

        with pytest.raises(FileNotFoundError):
            PredictionService(config)


class TestPrediction:
    """Test successful digit predictions."""

    def test_valid_prediction(
        self,
        prediction_service: PredictionService,
        image_bytes: bytes,
    ) -> None:
        result = prediction_service.predict(BytesIO(image_bytes))

        assert isinstance(result, PredictionResult)
        assert 0 <= result.digit < NUM_CLASSES
        assert 0.0 <= result.confidence <= 1.0

    def test_probability_distribution(
        self,
        prediction_service: PredictionService,
        image_bytes: bytes,
    ) -> None:
        result = prediction_service.predict(BytesIO(image_bytes))

        assert set(result.probabilities) == set(range(NUM_CLASSES))
        assert all(
            0.0 <= probability <= 1.0 for probability in result.probabilities.values()
        )
        assert sum(result.probabilities.values()) == pytest.approx(1.0)

    def test_prediction_consistency(
        self,
        prediction_service: PredictionService,
        image_bytes: bytes,
    ) -> None:
        result = prediction_service.predict(BytesIO(image_bytes))

        assert result.confidence == pytest.approx(result.probabilities[result.digit])
        assert result.confidence == pytest.approx(max(result.probabilities.values()))

    def test_repeated_predictions(
        self,
        prediction_service: PredictionService,
        image_bytes: bytes,
    ) -> None:
        first = prediction_service.predict(BytesIO(image_bytes))
        second = prediction_service.predict(BytesIO(image_bytes))

        assert first.digit == second.digit
        assert first.confidence == pytest.approx(second.confidence)
        assert first.probabilities == pytest.approx(second.probabilities)

    @pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
    def test_supported_image_formats(
        self,
        prediction_service: PredictionService,
        sample_image: Image.Image,
        image_format: str,
    ) -> None:
        with BytesIO() as buffer:
            sample_image.save(buffer, format=image_format)
            result = prediction_service.predict(buffer)

        assert isinstance(result, PredictionResult)
        assert 0 <= result.digit < NUM_CLASSES

    @pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
    def test_supported_image_modes(
        self,
        prediction_service: PredictionService,
        sample_image: Image.Image,
        mode: str,
    ) -> None:
        with BytesIO() as buffer:
            sample_image.convert(mode).save(buffer, format="PNG")
            result = prediction_service.predict(buffer)

        assert isinstance(result, PredictionResult)

    def test_file_pointer_at_end(
        self,
        prediction_service: PredictionService,
        image_bytes: bytes,
    ) -> None:
        with BytesIO(image_bytes) as buffer:
            buffer.seek(0, 2)
            result = prediction_service.predict(buffer)

        assert isinstance(result, PredictionResult)


class TestImageValidation:
    """Test rejection of invalid uploaded images."""

    def test_empty_file(
        self,
        prediction_service: PredictionService,
    ) -> None:
        with pytest.raises(
            InvalidImageError,
            match="Uploaded file is empty",
        ):
            prediction_service.predict(BytesIO())

    @pytest.mark.parametrize(
        "data",
        [
            b"not an image",
            b"\x00\x01\x02\x03",
            b"<html>Invalid image</html>",
        ],
    )
    def test_invalid_image(
        self,
        prediction_service: PredictionService,
        data: bytes,
    ) -> None:
        with pytest.raises(
            InvalidImageError,
            match="Uploaded file is not a valid image",
        ):
            prediction_service.predict(BytesIO(data))

    def test_truncated_image(
        self,
        prediction_service: PredictionService,
        image_bytes: bytes,
    ) -> None:
        with pytest.raises(InvalidImageError):
            prediction_service.predict(BytesIO(image_bytes[:20]))

    @pytest.mark.parametrize("image_format", ["BMP", "GIF", "TIFF"])
    def test_unsupported_image_format(
        self,
        prediction_service: PredictionService,
        sample_image: Image.Image,
        image_format: str,
    ) -> None:
        with BytesIO() as buffer:
            sample_image.save(buffer, format=image_format)

            with pytest.raises(
                UnsupportedImageFormatError,
                match="Unsupported image format",
            ):
                prediction_service.predict(buffer)

    def test_blank_image(
        self,
        prediction_service: PredictionService,
        blank_image_bytes: bytes,
    ) -> None:
        with pytest.raises(
            NoDigitDetectedError,
            match="No digit detected",
        ):
            prediction_service.predict(BytesIO(blank_image_bytes))

    def test_black_blank_image(
        self,
        prediction_service: PredictionService,
    ) -> None:
        image = Image.new("L", (200, 200), color=0)

        with BytesIO() as buffer:
            image.save(buffer, format="PNG")

            with pytest.raises(NoDigitDetectedError):
                prediction_service.predict(buffer)


class TestImageLimits:
    """Test upload size and image dimension limits."""

    def test_upload_size_exceeded(
        self,
        backend_config: BackendConfig,
        image_bytes: bytes,
    ) -> None:
        config = replace(
            backend_config,
            max_upload_size=len(image_bytes) - 1,
        )
        service = PredictionService(config)

        with pytest.raises(
            ImageTooLargeError,
            match="maximum allowed size",
        ):
            service.predict(BytesIO(image_bytes))

    def test_exact_upload_size_limit(
        self,
        backend_config: BackendConfig,
        image_bytes: bytes,
    ) -> None:
        config = replace(
            backend_config,
            max_upload_size=len(image_bytes),
        )
        service = PredictionService(config)

        result = service.predict(BytesIO(image_bytes))

        assert isinstance(result, PredictionResult)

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
        service = PredictionService(config)

        with pytest.raises(
            ImageTooLargeError,
            match="maximum allowed pixel count",
        ):
            service.predict(BytesIO(image_bytes))

    def test_exact_image_pixel_limit(
        self,
        backend_config: BackendConfig,
        sample_image: Image.Image,
        image_bytes: bytes,
    ) -> None:
        config = replace(
            backend_config,
            max_image_pixels=(sample_image.width * sample_image.height),
        )
        service = PredictionService(config)

        result = service.predict(BytesIO(image_bytes))

        assert isinstance(result, PredictionResult)

    def test_custom_allowed_formats(
        self,
        backend_config: BackendConfig,
        sample_image: Image.Image,
    ) -> None:
        config = replace(
            backend_config,
            allowed_image_formats=frozenset({"PNG"}),
        )
        service = PredictionService(config)

        with BytesIO() as buffer:
            sample_image.save(buffer, format="JPEG")

            with pytest.raises(UnsupportedImageFormatError):
                service.predict(buffer)
