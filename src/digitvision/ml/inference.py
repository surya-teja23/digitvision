"""Model loading and inference utilities for handwritten digit recognition."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from digitvision.ml.config import DEFAULT_INFERENCE_DEVICE
from digitvision.ml.model import MNISTCNN
from digitvision.ml.preprocess import preprocess_image


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Result of a handwritten digit prediction.

    Attributes:
        digit: Predicted digit label.
        confidence: Softmax probability of the predicted digit.
        probabilities: Mapping of digit labels to their softmax probabilities.
    """

    digit: int
    confidence: float
    probabilities: dict[int, float]


class DigitPredictor:
    """Load a trained CNN and perform handwritten digit inference.

    The model is loaded once during initialization and reused for
    subsequent predictions.

    Args:
        model_path: Path to the exported model artifact.
        device: Device used for inference. Defaults to CPU.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | torch.device = DEFAULT_INFERENCE_DEVICE,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")

        # Load the deployment artifact.
        artifact = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )

        # Validate artifact compatibility.
        if artifact["format_version"] != 1:
            raise ValueError(
                f"Unsupported model artifact format: {artifact['format_version']}"
            )

        if artifact["model_name"] != "MNISTCNN":
            raise ValueError(
                f"Unsupported model architecture: {artifact['model_name']}"
            )

        # Reconstruct the model and restore trained weights.
        self.model = MNISTCNN(**artifact["model_config"])

        self.model.load_state_dict(
            artifact["model_state_dict"],
            strict=True,
        )

        self.model.to(self.device)
        self.model.eval()

        # Load preprocessing configuration.
        preprocessing_config = artifact["preprocessing_config"]

        image_height, image_width = preprocessing_config["image_size"]

        if image_height != image_width:
            raise ValueError("Only square input images are supported.")

        if preprocessing_config["num_channels"] != 1:
            raise ValueError("Only single-channel grayscale images are supported.")

        self.image_size = image_height
        self.mean = float(preprocessing_config["mean"][0])
        self.std = float(preprocessing_config["std"][0])

        # Load class labels and model metadata.
        self.class_labels: tuple[int, ...] = tuple(artifact["class_labels"])

        if len(self.class_labels) != artifact["model_config"]["num_classes"]:
            raise ValueError("Class label count does not match model output size.")

        self.model_name: str = artifact["model_name"]
        self.experiment_name: str = artifact["experiment_name"]

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> PredictionResult:
        """Predict the digit contained in an input image.

        Args:
            image: PIL image containing a single handwritten digit.

        Returns:
            Predicted digit, confidence and class probabilities.

        Raises:
            ValueError: If the image contains no detectable foreground.
        """
        tensor = preprocess_image(
            image,
            mean=self.mean,
            std=self.std,
            image_size=self.image_size,
        )

        tensor = tensor.to(self.device)

        # Perform the forward pass.
        logits = self.model(tensor)

        # Convert logits into class probabilities.
        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_index = probabilities.max(dim=1)

        class_index = int(predicted_index.item())
        digit = self.class_labels[class_index]

        class_probabilities = dict(
            zip(
                self.class_labels,
                probabilities.squeeze(0).cpu().tolist(),
                strict=True,
            )
        )

        return PredictionResult(
            digit=digit,
            confidence=float(confidence.item()),
            probabilities=class_probabilities,
        )
