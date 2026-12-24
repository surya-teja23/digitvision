"""Image validation and digit prediction service."""

from io import BytesIO
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from digitvision.backend.config import BackendConfig
from digitvision.ml.inference import DigitPredictor, PredictionResult


class PredictionServiceError(Exception):
    """Base exception for prediction service errors."""


class InvalidImageError(PredictionServiceError):
    """Raised when an image is empty or corrupted."""


class ImageTooLargeError(PredictionServiceError):
    """Raised when an image exceeds configured limits."""


class UnsupportedImageFormatError(PredictionServiceError):
    """Raised when an image format is not supported."""


class NoDigitDetectedError(PredictionServiceError):
    """Raised when preprocessing cannot detect a digit."""


class PredictionService:
    """Validate uploaded images and perform digit recognition."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self.predictor = DigitPredictor(
            model_path=config.model_path,
            device=config.device,
        )

    def _read_file(self, file: BinaryIO) -> bytes:
        file.seek(0)

        data = file.read(self.config.max_upload_size + 1)

        if not data:
            raise InvalidImageError("Uploaded file is empty.")

        if len(data) > self.config.max_upload_size:
            raise ImageTooLargeError("Uploaded file exceeds the maximum allowed size.")

        return data

    def _decode_image(self, data: bytes) -> Image.Image:
        try:
            with Image.open(BytesIO(data)) as image:
                if image.format not in self.config.allowed_image_formats:
                    raise UnsupportedImageFormatError(
                        f"Unsupported image format: {image.format}."
                    )

                if image.width * image.height > self.config.max_image_pixels:
                    raise ImageTooLargeError(
                        "Image exceeds the maximum allowed pixel count."
                    )

                image.load()

                return image.copy()

        except (
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ImageTooLargeError("Image dimensions are too large.") from exc

        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise InvalidImageError("Uploaded file is not a valid image.") from exc

    def predict(self, file: BinaryIO) -> PredictionResult:
        """Validate an uploaded image and return its prediction."""

        data = self._read_file(file)

        with self._decode_image(data) as image:
            try:
                return self.predictor.predict(image)

            except ValueError as exc:
                if str(exc) == "No digit detected in the input image.":
                    raise NoDigitDetectedError(str(exc)) from exc

                raise
