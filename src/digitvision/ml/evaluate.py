"""Standalone model evaluation utilities for handwritten digit recognition."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
from torch import nn
from torch.utils.data import DataLoader

from digitvision.ml.config import (
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    MODEL_PATH,
    RESULTS_DIR,
)
from digitvision.ml.dataset import (
    NormalizationStats,
    create_test_dataloader,
)
from digitvision.ml.inference import DigitPredictor
from digitvision.ml.train import resolve_device


@dataclass(frozen=True, slots=True)
class PredictionCollection:
    """Predictions and aggregate metrics collected during evaluation."""

    targets: list[int]
    predictions: list[int]
    loss: float
    accuracy: float
    total_samples: int
    correct_predictions: int


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Complete classification evaluation results."""

    experiment_name: str
    model_name: str
    dataset: str
    evaluated_at: str
    model_path: str
    device: str

    loss: float
    accuracy: float

    total_samples: int
    correct_predictions: int
    incorrect_predictions: int

    macro_precision: float
    macro_recall: float
    macro_f1: float

    weighted_precision: float
    weighted_recall: float
    weighted_f1: float

    class_labels: list[int]
    classification_report: dict[str, Any]
    confusion_matrix: list[list[int]]

    evaluation_duration_seconds: float


@torch.inference_mode()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> PredictionCollection:
    """Collect predictions and calculate aggregate evaluation metrics.

    Args:
        model: Trained classification model.
        loader: DataLoader containing evaluation samples.
        criterion: Mean-reduced loss function.
        device: Device used for evaluation.

    Returns:
        Predictions, targets, loss and accuracy.
    """
    model.eval()

    targets: list[int] = []
    predictions: list[int] = []

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    non_blocking = device.type == "cuda"

    for images, labels in loader:
        images = images.to(
            device,
            non_blocking=non_blocking,
        )

        labels = labels.to(
            device,
            non_blocking=non_blocking,
        )

        logits = model(images)
        loss = criterion(logits, labels)

        predicted_labels = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += float(loss.item()) * batch_size

        total_correct += int((predicted_labels == labels).sum().item())

        total_samples += batch_size

        targets.extend(labels.cpu().tolist())

        predictions.extend(predicted_labels.cpu().tolist())

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader is empty.")

    return PredictionCollection(
        targets=targets,
        predictions=predictions,
        loss=total_loss / total_samples,
        accuracy=100.0 * total_correct / total_samples,
        total_samples=total_samples,
        correct_predictions=total_correct,
    )


def evaluate_model(
    predictor: DigitPredictor,
    loader: DataLoader,
) -> EvaluationResult:
    """Evaluate a trained DigitVision model.

    Args:
        predictor: Loaded DigitVision model and configuration.
        loader: DataLoader containing evaluation samples.

    Returns:
        Complete classification evaluation results.
    """
    start_time = time.perf_counter()

    criterion = nn.CrossEntropyLoss()

    collected = collect_predictions(
        model=predictor.model,
        loader=loader,
        criterion=criterion,
        device=predictor.device,
    )

    class_labels = list(predictor.class_labels)

    # MNIST labels correspond directly to model output indices.
    if class_labels != list(range(len(class_labels))):
        raise ValueError("Evaluation requires sequential MNIST class labels.")

    report = classification_report(
        collected.targets,
        collected.predictions,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )

    if not isinstance(report, dict):
        raise TypeError("Expected a classification report dictionary.")

    matrix = confusion_matrix(
        collected.targets,
        collected.predictions,
        labels=class_labels,
    )

    macro_avg = report["macro avg"]
    weighted_avg = report["weighted avg"]

    duration = time.perf_counter() - start_time

    return EvaluationResult(
        experiment_name=predictor.experiment_name,
        model_name=predictor.model_name,
        dataset="MNIST",
        evaluated_at=datetime.now(UTC).isoformat(),
        model_path=str(predictor.model_path),
        device=str(predictor.device),
        loss=collected.loss,
        accuracy=collected.accuracy,
        total_samples=collected.total_samples,
        correct_predictions=collected.correct_predictions,
        incorrect_predictions=(collected.total_samples - collected.correct_predictions),
        macro_precision=float(macro_avg["precision"]),
        macro_recall=float(macro_avg["recall"]),
        macro_f1=float(macro_avg["f1-score"]),
        weighted_precision=float(weighted_avg["precision"]),
        weighted_recall=float(weighted_avg["recall"]),
        weighted_f1=float(weighted_avg["f1-score"]),
        class_labels=class_labels,
        classification_report=report,
        confusion_matrix=matrix.tolist(),
        evaluation_duration_seconds=duration,
    )


def print_evaluation(result: EvaluationResult) -> None:
    """Display evaluation metrics in the terminal."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"Experiment: {result.experiment_name}")
    print(f"Model: {result.model_name}")
    print(f"Dataset: {result.dataset}")
    print(f"Device: {result.device}")

    print("\nOverall Results")
    print("-" * 60)

    print(f"Loss: {result.loss:.6f}")
    print(f"Accuracy: {result.accuracy:.4f}%")
    print(f"Total samples: {result.total_samples}")
    print(f"Correct predictions: {result.correct_predictions}")
    print(f"Incorrect predictions: {result.incorrect_predictions}")

    print("\nClassification Report")
    print("-" * 60)

    print(
        f"{'Class':<15}{'Precision':>10}{'Recall':>10}{'F1-score':>10}{'Support':>10}"
    )

    report = result.classification_report

    for label in result.class_labels:
        metrics = report[str(label)]

        print(
            f"{label!s:<15}"
            f"{metrics['precision']:>10.4f}"
            f"{metrics['recall']:>10.4f}"
            f"{metrics['f1-score']:>10.4f}"
            f"{int(metrics['support']):>10}"
        )

    print("-" * 60)

    for average in ("macro avg", "weighted avg"):
        metrics = report[average]

        print(
            f"{average:<15}"
            f"{metrics['precision']:>10.4f}"
            f"{metrics['recall']:>10.4f}"
            f"{metrics['f1-score']:>10.4f}"
            f"{int(metrics['support']):>10}"
        )

    print("\nConfusion Matrix")
    print("-" * 60)

    print("Actual/Pred" + "".join(f"{label:>6}" for label in result.class_labels))

    for label, row in zip(
        result.class_labels,
        result.confusion_matrix,
        strict=True,
    ):
        print(f"{label:>11}" + "".join(f"{value:>6}" for value in row))

    print(f"\nEvaluation duration: {result.evaluation_duration_seconds:.2f}s")


def save_evaluation_results(
    result: EvaluationResult,
    output_path: str | Path,
) -> None:
    """Save evaluation results as a JSON document."""
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            asdict(result),
            file,
            indent=4,
            allow_nan=False,
        )

        file.write("\n")


def main() -> None:
    """Run standalone MNIST model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DigitVision model."
    )

    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
    )

    parser.add_argument(
        "--download",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    device = resolve_device(args.device)

    predictor = DigitPredictor(
        model_path=args.model_path,
        device=device,
    )

    stats = NormalizationStats(
        mean=predictor.mean,
        std=predictor.std,
    )

    loader = create_test_dataloader(
        data_dir=args.data_dir,
        stats=stats,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        download=args.download,
    )

    result = evaluate_model(
        predictor=predictor,
        loader=loader,
    )

    print_evaluation(result)

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")

    output_path = (
        args.output
        if args.output is not None
        else RESULTS_DIR / f"evaluation_{timestamp}.json"
    )

    save_evaluation_results(
        result=result,
        output_path=output_path,
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
