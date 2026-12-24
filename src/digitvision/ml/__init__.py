"""Machine learning components for handwritten digit recognition.

Provides dataset preparation, image preprocessing, neural network
architectures, model training, evaluation and inference.
"""

from digitvision.ml.inference import DigitPredictor, PredictionResult
from digitvision.ml.model import MNISTCNN

__all__ = [
    "MNISTCNN",
    "DigitPredictor",
    "PredictionResult",
]
