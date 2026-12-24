# DigitVision — ML Experiments

## 1. Purpose

This document records machine learning experiments conducted during DigitVision development.

The objective is to systematically compare different neural network architectures, training configurations and preprocessing strategies.

Experiments will initially focus on MNIST digit classification.

All experiments should be reproducible and their results should be recorded.

---

## 2. Experiment Goals

The experiments should help answer questions such as:

- How well does a fully connected neural network perform on MNIST?
- Does a CNN improve classification performance?
- How do convolutional layers affect feature extraction?
- How does the number of channels affect model performance?
- What happens when kernel sizes change?
- How do pooling and padding affect feature-map dimensions?
- Which optimizer provides suitable convergence?
- How does batch size affect training?
- Does normalization improve model performance?
- How do different learning rates affect convergence?
- Which model provides the best balance of performance and complexity?

Experiments should be conducted systematically, changing a limited number of variables at a time where practical.

---

## 3. Experiment Organization

Experiments will primarily be developed in:

```text
notebooks/
├── 01_exploration.ipynb
├── 02_baseline.ipynb
└── 03_cnn_experiments.ipynb
```

Reusable implementation will eventually be moved into:

```text
src/digitvision/ml/
```

Model artifacts will be stored under:

```text
models/
├── checkpoints/
└── saved/
```

This document acts as the central experiment record.

Detailed plots, code and analysis can remain in the corresponding notebooks.

---

## 4. Experiment Naming Convention

Use a consistent naming convention for experiments.

Recommended format:

```text
EXP-<NUMBER>-<MODEL>-<DESCRIPTION>
```

Examples:

```text
EXP-001-MLP-baseline
EXP-002-CNN-basic
EXP-003-CNN-more-channels
EXP-004-CNN-different-kernel
EXP-005-CNN-optimizer-comparison
```

Each experiment should have a unique identifier.

Use the identifier when naming saved checkpoints and experiment artifacts where appropriate.

---

## 5. Baseline Experiment

The first model will be a fully connected neural network.

Purpose:

- Establish a baseline performance.
- Understand how a neural network classifies MNIST images.
- Compare fully connected layers with convolutional layers.

Planned configuration:

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Model | Fully connected neural network |
| Input image | 28 × 28 |
| Input features | 784 |
| Output classes | 10 |
| Loss function | CrossEntropyLoss |
| Optimizer | To be selected |
| Batch size | To be selected |
| Learning rate | To be selected |
| Epochs | To be selected |

The final configuration and results must be recorded after the experiment is implemented.

---

## 6. CNN Experiments

CNN experiments will explore different architectures and training configurations.

Possible areas of experimentation:

### 6.1 Architecture

- Number of convolutional layers.
- Number of output channels.
- Kernel sizes.
- Stride.
- Padding.
- Pooling operations.
- Fully connected layer dimensions.
- Activation functions.
- Dropout and regularization.

### 6.2 Training Configuration

- Batch size.
- Learning rate.
- Optimizer.
- Number of epochs.
- Learning rate scheduling.
- Weight decay.

### 6.3 Data Processing

- Pixel scaling.
- Normalization.
- Data augmentation where appropriate.
- Input image preprocessing.

Changes should be documented so their impact can be evaluated.

---

## 7. Standard Experiment Configuration

For every experiment, record the following information.

### Identification

- Experiment ID.
- Experiment name.
- Date.
- Objective.
- Notebook or implementation file.

### Dataset

- Dataset version or source.
- Training dataset size.
- Validation dataset size.
- Test dataset size.
- Preprocessing configuration.
- Random seed.

### Model

- Model architecture.
- Number of layers.
- Convolutional channel counts.
- Kernel sizes.
- Pooling configuration.
- Activation functions.
- Number of trainable parameters.

### Training

- Loss function.
- Optimizer.
- Learning rate.
- Batch size.
- Number of epochs.
- Weight decay or other regularization.
- Hardware used.
- Training duration.

### Evaluation

- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Test accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Important observations.

Record only metrics that were actually measured.

---

## 8. Experiment Results Template

Use the following template for every completed experiment.

### Experiment: EXP-XXX

**Objective:**

Describe what this experiment is trying to investigate.

**Model Architecture:**

Describe the model and its important layers.

**Dataset Configuration:**

Record the dataset split and preprocessing.

**Training Configuration:**

| Parameter | Value |
|---|---|
| Loss function | |
| Optimizer | |
| Learning rate | |
| Batch size | |
| Epochs | |
| Random seed | |
| Device | |

**Model Information:**

| Metric | Value |
|---|---|
| Trainable parameters | |
| Training duration | |
| Best validation epoch | |

**Evaluation Results:**

| Metric | Training | Validation | Test |
|---|---:|---:|---:|
| Loss | | | |
| Accuracy | | | |
| Precision | | | |
| Recall | | | |
| F1-score | | | |

Use suitable aggregation methods for multiclass metrics and document the averaging strategy.

**Observations:**

- What worked?
- What did not work?
- Were there signs of overfitting?
- What can be learned from the results?

**Conclusion:**

Summarize the findings.

**Next Experiment:**

Describe the next experiment or improvement worth investigating.

---

## 9. Model Comparison

The main objective is to compare models fairly.

A comparison table should eventually contain:

| Experiment | Architecture | Parameters | Validation Accuracy | Test Accuracy | Training Time |
|---|---|---:|---:|---:|---:|
| EXP-001 | MLP | TBD | TBD | TBD | TBD |
| EXP-002 | Basic CNN | TBD | TBD | TBD | TBD |
| EXP-003 | Improved CNN | TBD | TBD | TBD | TBD |

Update this table only with actual experiment results.

When comparing models:

- Use the same dataset splits.
- Keep evaluation procedures consistent.
- Record preprocessing differences.
- Avoid selecting models based only on training accuracy.
- Use validation performance for model selection.
- Use the test set for final evaluation.

---

## 10. Reproducibility

Every experiment should be reproducible as far as practical.

Record:

- Random seeds.
- Dataset split configuration.
- Model architecture.
- Hyperparameters.
- Dependency and framework versions where relevant.
- Hardware and device information.
- Training configuration.

When an experiment produces a promising result, preserve the associated model checkpoint and configuration.

Do not rely only on notebook execution state.

---

## 11. Model Artifacts

Use the following storage locations:

```text
models/
├── checkpoints/
│   ├── exp_001_checkpoint.pth
│   └── exp_002_checkpoint.pth
│
└── saved/
    └── best_model.pth
```

These names are examples; actual artifact names should reflect the experiment identifiers.

Checkpoints may contain:

- Model state dictionary.
- Optimizer state dictionary.
- Current epoch.
- Best validation metric.
- Relevant training metadata.

Selected models should have their architecture and preprocessing configuration documented.

Avoid overwriting useful checkpoints.

Large model artifacts should not be committed to Git unless explicitly required.

---

## 12. Experiment Tracking Rules for AI Agents

AI coding agents must follow these rules:

1. Do not invent experiment results.
2. Do not fabricate accuracy or performance metrics.
3. Do not mark experiments completed before execution.
4. Record actual configurations used for training.
5. Keep experiment identifiers unique.
6. Document meaningful architecture changes.
7. Preserve promising model checkpoints.
8. Update comparison tables using measured results only.
9. Explain why an experiment is being conducted.
10. Distinguish planned experiments from completed experiments.

When modifying an existing experiment, preserve its original results and create a new experiment entry if the configuration changes materially.

---

## 13. Current Experiment Status

As of December 14, 2026:

| Experiment | Status |
|---|---|
| Dataset exploration | In progress / partially completed |
| Baseline MLP | Not started |
| Basic CNN | Not started |
| CNN architecture comparisons | Not started |
| Optimizer comparisons | Not started |
| Final model selection | Not started |

No model performance results should be recorded until the corresponding experiments have actually been run.

---

## 14. Final Objective

The experiments should lead to a well-understood and appropriately evaluated CNN model for handwritten digit recognition.

The final selected model should be:

- Accurate on unseen MNIST images.
- Reproducible.
- Efficient enough for application inference.
- Compatible with the preprocessing pipeline.
- Documented and saved for use by the FastAPI backend.
