"""Tests for DigitVision model evaluation utilities."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from digitvision.ml.config import INPUT_SHAPE, NUM_CLASSES
from digitvision.ml.evaluate import (
    EvaluationResult,
    PredictionCollection,
    collect_predictions,
    evaluate_model,
    print_evaluation,
    save_evaluation_results,
)
from digitvision.ml.inference import DigitPredictor
from digitvision.ml.model import MNISTCNN


@pytest.fixture
def known_predictions() -> tuple[torch.Tensor, torch.Tensor]:
    """Return predetermined logits and target labels."""
    predictions = torch.tensor([0, 1, 1, 2, 0])
    targets = torch.tensor([0, 1, 2, 2, 0])

    logits = torch.zeros((5, NUM_CLASSES))
    logits.scatter_(1, predictions.unsqueeze(1), 5.0)

    return logits, targets


@pytest.fixture
def known_dataloader(
    known_predictions: tuple[torch.Tensor, torch.Tensor],
) -> DataLoader:
    """Create a DataLoader with a final partial batch."""
    logits, targets = known_predictions

    dataset = TensorDataset(logits, targets)

    return DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )


@pytest.fixture
def predictor(
    model_artifact_path: Path,
    device: torch.device,
) -> DigitPredictor:
    """Load a temporary model artifact for evaluation."""
    return DigitPredictor(
        model_path=model_artifact_path,
        device=device,
    )


@pytest.fixture
def evaluation_result(
    predictor: DigitPredictor,
    known_dataloader: DataLoader,
    monkeypatch: pytest.MonkeyPatch,
) -> EvaluationResult:
    """Evaluate predetermined predictions through the evaluation pipeline."""
    monkeypatch.setattr(
        predictor,
        "model",
        nn.Identity(),
    )

    return evaluate_model(
        predictor=predictor,
        loader=known_dataloader,
    )


# Prediction collection


def test_collect_predictions_returns_result(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Return a valid prediction collection."""
    result = collect_predictions(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert isinstance(result, PredictionCollection)
    assert math.isfinite(result.loss)
    assert result.loss >= 0.0
    assert 0.0 <= result.accuracy <= 100.0


def test_collect_predictions_sample_counts(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Collect predictions for every sample."""
    result = collect_predictions(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert result.total_samples == 8
    assert len(result.targets) == 8
    assert len(result.predictions) == 8

    assert 0 <= result.correct_predictions <= 8


def test_collect_predictions_known_labels(
    known_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Collect the expected targets and predicted labels."""
    result = collect_predictions(
        model=nn.Identity(),
        loader=known_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert result.targets == [0, 1, 2, 2, 0]
    assert result.predictions == [0, 1, 1, 2, 0]


def test_collect_predictions_accuracy(
    known_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Calculate exact accuracy from known predictions."""
    result = collect_predictions(
        model=nn.Identity(),
        loader=known_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert result.total_samples == 5
    assert result.correct_predictions == 4
    assert result.accuracy == pytest.approx(80.0)


def test_collect_predictions_weighted_loss(
    known_predictions: tuple[torch.Tensor, torch.Tensor],
    known_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Weight batch losses by their sample counts."""
    logits, targets = known_predictions

    criterion = nn.CrossEntropyLoss()

    expected_loss = criterion(logits, targets).item()

    result = collect_predictions(
        model=nn.Identity(),
        loader=known_dataloader,
        criterion=criterion,
        device=device,
    )

    assert result.loss == pytest.approx(expected_loss)


def test_collect_predictions_enables_eval_mode(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Switch the model to evaluation mode."""
    model.train()

    collect_predictions(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert all(not module.training for module in model.modules())


def test_collect_predictions_preserves_model_state(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Ensure evaluation does not modify model state."""
    original_state = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }

    collect_predictions(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(
            tensor,
            original_state[name],
            rtol=0.0,
            atol=0.0,
        )


def test_collect_predictions_does_not_create_gradients(
    model: MNISTCNN,
    sample_dataloader: DataLoader,
    device: torch.device,
) -> None:
    """Avoid gradient calculation during evaluation."""
    model.zero_grad(set_to_none=True)

    collect_predictions(
        model=model,
        loader=sample_dataloader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    assert all(parameter.grad is None for parameter in model.parameters())


def test_collect_predictions_rejects_empty_loader(
    model: MNISTCNN,
    device: torch.device,
) -> None:
    """Reject evaluation without any samples."""
    dataset = TensorDataset(
        torch.empty((0, *INPUT_SHAPE)),
        torch.empty((0,), dtype=torch.long),
    )

    loader = DataLoader(dataset, batch_size=4)

    with pytest.raises(ValueError, match="empty"):
        collect_predictions(
            model=model,
            loader=loader,
            criterion=nn.CrossEntropyLoss(),
            device=device,
        )


# Model evaluation


def test_evaluate_model_returns_result(
    evaluation_result: EvaluationResult,
) -> None:
    """Return a valid evaluation result."""
    assert isinstance(
        evaluation_result,
        EvaluationResult,
    )

    assert math.isfinite(evaluation_result.loss)
    assert evaluation_result.loss >= 0.0

    assert evaluation_result.evaluation_duration_seconds >= 0.0


def test_evaluation_metadata(
    evaluation_result: EvaluationResult,
    predictor: DigitPredictor,
) -> None:
    """Preserve model and evaluation metadata."""
    assert evaluation_result.model_name == predictor.model_name

    assert evaluation_result.experiment_name == predictor.experiment_name

    assert evaluation_result.dataset == "MNIST"

    assert evaluation_result.model_path == str(predictor.model_path)

    assert evaluation_result.device == str(predictor.device)

    assert evaluation_result.evaluated_at


def test_evaluation_sample_counts(
    evaluation_result: EvaluationResult,
) -> None:
    """Report correct and incorrect prediction counts."""
    assert evaluation_result.total_samples == 5
    assert evaluation_result.correct_predictions == 4
    assert evaluation_result.incorrect_predictions == 1

    assert evaluation_result.accuracy == pytest.approx(80.0)


def test_evaluation_class_labels(
    evaluation_result: EvaluationResult,
) -> None:
    """Preserve the complete MNIST class label sequence."""
    assert evaluation_result.class_labels == list(range(NUM_CLASSES))


def test_evaluation_confusion_matrix_shape(
    evaluation_result: EvaluationResult,
) -> None:
    """Include all ten digit classes in the confusion matrix."""
    matrix = evaluation_result.confusion_matrix

    assert len(matrix) == NUM_CLASSES

    assert all(len(row) == NUM_CLASSES for row in matrix)


def test_evaluation_confusion_matrix_values(
    evaluation_result: EvaluationResult,
) -> None:
    """Verify confusion matrix entries using known predictions."""
    expected = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]

    expected[0][0] = 2
    expected[1][1] = 1
    expected[2][1] = 1
    expected[2][2] = 1

    assert evaluation_result.confusion_matrix == expected


def test_confusion_matrix_total_samples(
    evaluation_result: EvaluationResult,
) -> None:
    """Account for every evaluated sample."""
    matrix = evaluation_result.confusion_matrix

    total = sum(sum(row) for row in matrix)

    assert total == evaluation_result.total_samples


def test_confusion_matrix_diagonal(
    evaluation_result: EvaluationResult,
) -> None:
    """Match diagonal entries with correct predictions."""
    matrix = evaluation_result.confusion_matrix

    diagonal_sum = sum(matrix[index][index] for index in range(NUM_CLASSES))

    assert diagonal_sum == evaluation_result.correct_predictions


# Classification report


def test_classification_report_contains_all_classes(
    evaluation_result: EvaluationResult,
) -> None:
    """Include metrics for every MNIST digit."""
    report = evaluation_result.classification_report

    for digit in range(NUM_CLASSES):
        assert str(digit) in report

    assert "accuracy" in report
    assert "macro avg" in report
    assert "weighted avg" in report


@pytest.mark.parametrize(
    ("digit", "precision", "recall", "f1", "support"),
    [
        (0, 1.0, 1.0, 1.0, 2),
        (1, 0.5, 1.0, 2.0 / 3.0, 1),
        (2, 1.0, 0.5, 2.0 / 3.0, 2),
    ],
)
def test_classification_report_per_class_metrics(
    evaluation_result: EvaluationResult,
    digit: int,
    precision: float,
    recall: float,
    f1: float,
    support: int,
) -> None:
    """Verify precision, recall, F1 and support per class."""
    metrics = evaluation_result.classification_report[str(digit)]

    assert metrics["precision"] == pytest.approx(precision)
    assert metrics["recall"] == pytest.approx(recall)
    assert metrics["f1-score"] == pytest.approx(f1)
    assert metrics["support"] == support


@pytest.mark.parametrize("digit", range(3, NUM_CLASSES))
def test_classification_report_missing_classes(
    evaluation_result: EvaluationResult,
    digit: int,
) -> None:
    """Handle classes with no samples or predictions."""
    metrics = evaluation_result.classification_report[str(digit)]

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1-score"] == 0.0
    assert metrics["support"] == 0


def test_classification_report_accuracy(
    evaluation_result: EvaluationResult,
) -> None:
    """Keep report accuracy consistent with percentage accuracy."""
    report = evaluation_result.classification_report

    assert report["accuracy"] == pytest.approx(0.8)

    assert report["accuracy"] * 100 == pytest.approx(evaluation_result.accuracy)


def test_classification_report_total_support(
    evaluation_result: EvaluationResult,
) -> None:
    """Match class support with the evaluated sample count."""
    report = evaluation_result.classification_report

    total_support = sum(report[str(digit)]["support"] for digit in range(NUM_CLASSES))

    assert total_support == evaluation_result.total_samples


# Aggregated metrics


def test_evaluation_macro_metrics(
    evaluation_result: EvaluationResult,
) -> None:
    """Calculate unweighted averages across all ten classes."""
    expected_precision = (1.0 + 0.5 + 1.0) / NUM_CLASSES
    expected_recall = (1.0 + 1.0 + 0.5) / NUM_CLASSES

    expected_f1 = (1.0 + 2.0 / 3.0 + 2.0 / 3.0) / NUM_CLASSES

    assert evaluation_result.macro_precision == pytest.approx(expected_precision)

    assert evaluation_result.macro_recall == pytest.approx(expected_recall)

    assert evaluation_result.macro_f1 == pytest.approx(expected_f1)


def test_evaluation_weighted_metrics(
    evaluation_result: EvaluationResult,
) -> None:
    """Calculate support-weighted classification metrics."""
    expected_precision = (2 * 1.0 + 1 * 0.5 + 2 * 1.0) / 5

    expected_recall = (2 * 1.0 + 1 * 1.0 + 2 * 0.5) / 5

    expected_f1 = (2 * 1.0 + 1 * (2.0 / 3.0) + 2 * (2.0 / 3.0)) / 5

    assert evaluation_result.weighted_precision == pytest.approx(expected_precision)

    assert evaluation_result.weighted_recall == pytest.approx(expected_recall)

    assert evaluation_result.weighted_f1 == pytest.approx(expected_f1)


def test_evaluation_metrics_are_bounded(
    evaluation_result: EvaluationResult,
) -> None:
    """Keep precision, recall and F1 within their valid range."""
    metrics = (
        evaluation_result.macro_precision,
        evaluation_result.macro_recall,
        evaluation_result.macro_f1,
        evaluation_result.weighted_precision,
        evaluation_result.weighted_recall,
        evaluation_result.weighted_f1,
    )

    assert all(math.isfinite(metric) and 0.0 <= metric <= 1.0 for metric in metrics)


def test_evaluate_model_rejects_nonsequential_labels(
    predictor: DigitPredictor,
    known_dataloader: DataLoader,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject class mappings unsupported by MNIST evaluation."""
    monkeypatch.setattr(
        predictor,
        "model",
        nn.Identity(),
    )

    monkeypatch.setattr(
        predictor,
        "class_labels",
        tuple(reversed(range(NUM_CLASSES))),
    )

    with pytest.raises(ValueError, match="sequential"):
        evaluate_model(
            predictor=predictor,
            loader=known_dataloader,
        )


def test_evaluate_model_with_real_cnn(
    predictor: DigitPredictor,
    sample_dataloader: DataLoader,
) -> None:
    """Evaluate a reconstructed CNN on synthetic image data."""
    result = evaluate_model(
        predictor=predictor,
        loader=sample_dataloader,
    )

    assert result.total_samples == 8

    assert (
        result.correct_predictions + result.incorrect_predictions
        == result.total_samples
    )

    assert result.accuracy == pytest.approx(
        100.0 * result.correct_predictions / result.total_samples
    )

    assert math.isfinite(result.loss)


# Console output


def test_print_evaluation(
    evaluation_result: EvaluationResult,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Print evaluation information to the console."""
    print_evaluation(evaluation_result)

    captured = capsys.readouterr()
    output = captured.out.lower()

    assert "accuracy" in output
    assert "loss" in output
    assert "80.00" in output
    assert "confusion matrix" in output
    assert evaluation_result.model_name.lower() in output


# Evaluation result persistence


def test_save_evaluation_results_creates_file(
    evaluation_result: EvaluationResult,
    tmp_path: Path,
) -> None:
    """Create an evaluation results file."""
    output_path = tmp_path / "evaluation.json"

    save_evaluation_results(
        result=evaluation_result,
        output_path=output_path,
    )

    assert output_path.is_file()


def test_save_evaluation_results_creates_directories(
    evaluation_result: EvaluationResult,
    tmp_path: Path,
) -> None:
    """Create missing parent directories."""
    output_path = tmp_path / "models" / "results" / "evaluation.json"

    save_evaluation_results(
        result=evaluation_result,
        output_path=output_path,
    )

    assert output_path.is_file()


def test_save_evaluation_results_json_content(
    evaluation_result: EvaluationResult,
    tmp_path: Path,
) -> None:
    """Preserve every evaluation result field in JSON."""
    output_path = tmp_path / "evaluation.json"

    save_evaluation_results(
        result=evaluation_result,
        output_path=output_path,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved = json.load(file)

    assert saved == asdict(evaluation_result)


def test_save_evaluation_results_accepts_string_path(
    evaluation_result: EvaluationResult,
    tmp_path: Path,
) -> None:
    """Support string output paths."""
    output_path = tmp_path / "evaluation.json"

    save_evaluation_results(
        result=evaluation_result,
        output_path=str(output_path),
    )

    assert output_path.is_file()


def test_save_evaluation_results_round_trip(
    evaluation_result: EvaluationResult,
    tmp_path: Path,
) -> None:
    """Reconstruct an evaluation result from its JSON representation."""
    output_path = tmp_path / "evaluation.json"

    save_evaluation_results(
        result=evaluation_result,
        output_path=output_path,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved = json.load(file)

    restored = EvaluationResult(**saved)

    assert restored == evaluation_result
