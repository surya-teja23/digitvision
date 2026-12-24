# AGENTS.md

# DigitVision — AI Coding Agent Instructions

## 1. Project Overview

DigitVision is a handwritten digit recognition project built using Machine Learning, Deep Learning, PyTorch, FastAPI and a frontend application.

The goal is to build an application that recognizes handwritten digits (0–9) from images.

The project uses the MNIST dataset, which contains 28 × 28 grayscale images of handwritten digits.

DigitVision has two major components:

1. **Machine Learning:** Dataset exploration, preprocessing, neural network development, CNN experiments, training, evaluation and inference using PyTorch.
2. **Application:** A FastAPI backend and a frontend that allows users to draw or upload handwritten digits and receive predictions.

This project is also a learning exercise. Code should be implemented with an emphasis on clarity, maintainability and understanding the underlying concepts.

---

## 2. Technology Stack

Use the following technologies unless an explicit project decision changes them.

| Area | Technology |
|---|---|
| Programming language | Python |
| Python version | 3.12 |
| Package manager | uv |
| ML framework | PyTorch |
| Computer vision | torchvision |
| Dataset | MNIST |
| Numerical computing | NumPy |
| Image processing | Pillow |
| ML utilities | scikit-learn |
| Backend | FastAPI |
| ASGI server | Uvicorn |
| Testing | pytest |
| Code quality | Ruff |
| Notebooks | Jupyter / IPykernel |
| Visualization | Matplotlib |
| Containerization | Docker |
| Frontend | To be decided |

PyTorch is configured to use CUDA 12.8 (cu128) for GPU acceleration when compatible NVIDIA hardware and drivers are available.

---

## 3. Project Architecture

The project follows a single Python package architecture.

Important rules:

- Maintain one `pyproject.toml`.
- Maintain one `.venv`.
- Maintain one `uv.lock`.
- Keep ML and backend code inside the same `digitvision` Python package.
- Do not create separate Python projects for ML and backend.
- Do not introduce additional package managers without approval.

### Project structure

```text
digitvision/
│
├── data/
│   ├── raw/
│   │   └── MNIST/
│   │       └── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_baseline.ipynb
│   └── 03_cnn_experiments.ipynb
│
├── models/
│   ├── checkpoints/
│   └── saved/
│
├── src/
│   └── digitvision/
│       ├── __init__.py
│       ├── ml/
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   ├── preprocess.py
│       │   ├── model.py
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   └── inference.py
│       │
│       └── backend/
│           ├── __init__.py
│           ├── main.py
│           ├── api/
│           │   ├── __init__.py
│           │   └── routes.py
│           ├── schemas/
│           │   ├── __init__.py
│           │   └── prediction.py
│           └── services/
│               ├── __init__.py
│               └── predictor.py
│
├── frontend/
│
├── tests/
│   ├── ml/
│   └── backend/
│
├── scripts/
│   └── download_dataset.py
│
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── roadmap.md
│   ├── experiments.md
│   ├── model_card.md
│   ├── api.md
│   └── decision/
│       ├── 01-use-pytorch.md
│       └── 02-use-fastapi.md
│
├── pyproject.toml
├── uv.lock
├── README.md
├── AGENTS.md
├── Dockerfile
└── compose.yaml
```

Some files and folders may remain empty until their implementation phase.

Do not create unnecessary files or folders simply to fill the structure.

---

## 4. Architectural Responsibilities

### Machine Learning — `src/digitvision/ml/`

- `dataset.py`: MNIST dataset loading and dataset-related utilities.
- `preprocess.py`: Image preprocessing and transformations.
- `model.py`: Neural network and CNN architecture definitions.
- `train.py`: Model training logic.
- `evaluate.py`: Model evaluation and metrics.
- `inference.py`: Loading trained models and generating predictions.

Keep responsibilities separated. Avoid mixing model architecture, training, evaluation and inference into one large module.

### Backend — `src/digitvision/backend/`

- `main.py`: FastAPI application creation and configuration.
- `api/routes.py`: API endpoint definitions.
- `schemas/prediction.py`: Request and response schemas.
- `services/predictor.py`: Prediction service connecting the API to ML inference.

The backend should not contain model architecture or training logic. It should use the ML package for inference.

### Frontend — `frontend/`

The frontend will allow users to:

- Draw a handwritten digit.
- Upload an image containing a digit.
- Submit the image to the backend.
- Display the predicted digit and confidence.

The frontend framework has not yet been decided. Do not choose one without discussion.

---

## 5. Development Rules

### Python

- Use Python 3.12.
- Follow clean, readable Python practices.
- Use type hints for functions and public interfaces where appropriate.
- Use meaningful variable and function names.
- Prefer small functions with clear responsibilities.
- Avoid unnecessary abstractions.
- Avoid duplicated logic.
- Add docstrings to important public classes and functions.
- Handle errors explicitly.
- Do not silently suppress exceptions.

### PyTorch

- Use PyTorch for neural network development and training.
- Use `torch.nn.Module` for model definitions.
- Use `torch.utils.data.Dataset` and `DataLoader` where appropriate.
- Keep training and evaluation logic separate.
- Use `model.train()` during training.
- Use `model.eval()` during evaluation and inference.
- Use `torch.no_grad()` or `torch.inference_mode()` for inference where appropriate.
- Handle CPU and CUDA device selection properly.
- Do not hardcode CUDA availability.
- Preserve reproducibility through appropriate random seeds.
- Save model state dictionaries rather than serializing entire model objects unless there is a specific reason.

### FastAPI

- Keep API routes separate from business logic.
- Use Pydantic schemas for request and response validation.
- Keep prediction logic inside the service layer.
- Validate uploaded image files.
- Return meaningful HTTP status codes and error messages.
- Do not train models inside API request handlers.
- Load the trained model in an appropriate application lifecycle.
- Avoid loading the model again for every prediction request.

### Testing

- Use pytest.
- Add tests for new functionality where appropriate.
- Keep ML tests under `tests/ml/`.
- Keep backend tests under `tests/backend/`.
- Test preprocessing, model output shapes, inference and API behavior.
- Do not remove existing tests merely to make a test suite pass.

### Code Quality

- Use Ruff for linting and formatting.
- Follow the project's existing configuration in `pyproject.toml`.
- Avoid adding dependencies without a clear need.
- Use `uv add` for runtime dependencies.
- Use `uv add --dev` for development dependencies.
- Do not manually edit `uv.lock`.

---

## 6. Dataset and Data Handling

- Use the official MNIST dataset through torchvision.
- Keep downloaded raw data under `data/raw/`.
- Keep processed data under `data/processed/`.
- Do not commit large datasets to Git.
- Do not modify the original raw dataset.
- Keep preprocessing consistent between training and inference.
- Document any preprocessing changes that affect model behavior.

MNIST images are 28 × 28 grayscale images with labels from 0 to 9.

Be explicit about tensor shapes, channel dimensions, normalization and data types.

---

## 7. Model and Experiment Management

- Store training checkpoints under `models/checkpoints/`.
- Store selected trained models under `models/saved/`.
- Do not overwrite the best model without a deliberate decision.
- Record experiment configurations and evaluation results in `docs/experiments.md`.
- Track relevant metrics such as accuracy, precision, recall and F1-score.
- Use a confusion matrix for classification error analysis.
- Keep training notebooks organized and reproducible.

---

## 8. Dependency and Environment Management

Use `uv` for dependency and environment management.

- `pyproject.toml` is the source of project dependency configuration.
- `uv.lock` records resolved dependency versions.
- `.venv` is the project's virtual environment.
- Do not create another virtual environment inside a subdirectory.
- Do not use `pip install` as the normal dependency management workflow.
- Preserve the PyTorch CUDA 12.8 index configuration.
- Do not replace the default PyPI index with the PyTorch CUDA index.
- Keep PyTorch and torchvision pinned to the named `pytorch-cu128` index using the existing `tool.uv.sources` configuration.

---

## 9. Documentation

Documentation is part of the project, not an afterthought.

Keep these files updated when relevant:

- `docs/architecture.md`: Architecture and component responsibilities.
- `docs/dataset.md`: Dataset information and preprocessing.
- `docs/roadmap.md`: Project phases and progress.
- `docs/experiments.md`: Model experiments and results.
- `docs/model_card.md`: Selected model information and limitations.
- `docs/api.md`: API contracts and endpoint documentation.
- `docs/decision/`: Important technical decisions.

Do not claim that a feature is implemented when it is only planned.

Distinguish clearly between:
- Planned
- In progress
- Implemented
- Tested
- Completed

---

## 10. Agentic Coding Workflow

Before making changes:

1. Read this file.
2. Inspect the relevant project files.
3. Understand the existing implementation.
4. Check relevant documentation.
5. Identify the smallest set of changes needed.

While making changes:

1. Follow the existing architecture.
2. Avoid unrelated modifications.
3. Do not introduce new technologies without approval.
4. Explain important implementation decisions.
5. Keep changes focused and easy to review.

After making changes:

1. Run relevant tests.
2. Run Ruff checks where applicable.
3. Fix issues introduced by the changes.
4. Update relevant documentation.
5. Summarize the files changed.
6. Report tests and checks actually executed.
7. Mention anything that remains incomplete.

Never claim tests passed if they were not executed.

---

## 11. Important Constraints

- Do not redesign the architecture without discussing it first.
- Do not change the selected technology stack without approval.
- Do not introduce unnecessary dependencies.
- Do not duplicate ML functionality inside the backend.
- Do not put training logic in API routes.
- Do not mix experimental notebook code with production modules unnecessarily.
- Do not commit secrets, credentials, API keys or personal information.
- Do not delete user data, trained models or datasets without explicit approval.
- Do not silently make destructive changes.
- Do not fabricate experiment results or model performance.

When project requirements are unclear, ask before making assumptions.

---

## 12. Learning-Oriented Development

DigitVision is both a software project and a learning project.

When implementing something new:

- Explain what it does.
- Explain why it is needed.
- Explain how it fits into DigitVision.
- Explain important design decisions.
- Explain relevant tensor shapes and data flow for ML code.
- Prefer understandable implementations over unnecessarily clever code.

Do not implement large amounts of code without explaining the approach.

The goal is not merely to make DigitVision work. The goal is to understand how and why it works.
