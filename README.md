# DigitVision

An end-to-end handwritten digit recognition application built with PyTorch, FastAPI and React.

DigitVision recognizes handwritten digits (0–9) from user-drawn or uploaded images using a Convolutional Neural Network trained on the MNIST dataset.

## Features

- Interactive digit drawing canvas with adjustable brush size, undo and clear.
- Image upload with drag-and-drop support.
- Real-time digit prediction.
- Prediction confidence and per-digit probability visualization.
- Model information and backend health monitoring.
- Responsive interface with light and dark themes.
- CPU inference and CUDA-accelerated training.
- Dockerized frontend and backend.
- Automated code quality checks, testing and CI/CD.

## Model Performance

The final CNN was selected after experimenting with different architectures, regularization techniques, data augmentation and learning rate scheduling.

| Metric | Baseline MLP | Final CNN |
|---|---:|---:|
| Test accuracy | 98.03% | 99.62% |
| Trainable parameters | 567,434 | 436,202 |
| Misclassified test samples | 197 | 38 |

The final CNN achieves higher classification accuracy while using approximately 23% fewer parameters than the baseline MLP.

### Final CNN Architecture

```text
Input (1 × 28 × 28)
        ↓
Convolutional Block (32 channels)
        ↓
Convolutional Block (64 channels)
        ↓
Convolutional Block (128 channels)
        ↓
Flatten (1152)
        ↓
Linear (128) → ReLU → Dropout
        ↓
Linear (10)
        ↓
Output Logits
```

Each convolutional block contains two convolutional layers with batch normalization and ReLU activation, followed by max pooling.

## Technology Stack

| Category | Technologies |
|---|---|
| Machine Learning | PyTorch, Torchvision, scikit-learn |
| Dataset | MNIST |
| Image Processing | NumPy, Pillow |
| Visualization | Matplotlib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | React, TypeScript, Vite |
| UI | Tailwind CSS, shadcn/ui, Base UI, Lucide |
| HTTP Client | Axios |
| Package Management | uv, pnpm |
| Testing | pytest |
| Code Quality | Ruff, Pyrefly, ESLint, Prettier |
| Containerization | Docker, Docker Compose, Nginx |
| CI/CD | GitHub Actions, GitHub Container Registry |

## Application Architecture

```mermaid
flowchart TD
    A[User] --> B[React Frontend]
    B -->|HTTP Request| C[FastAPI Backend]
    C --> D[Prediction Service]
    D --> E[Image Preprocessing]
    E --> F[PyTorch CNN]
    F --> G[Prediction and Probabilities]
    G --> C
    C -->|JSON Response| B
```

## Project Structure

```text
digitvision/
├── .github/              # CI/CD workflows
├── data/                 # Dataset storage
├── notebooks/            # ML exploration and experiments
├── models/
│   ├── checkpoints/      # Training checkpoints
│   ├── saved/            # Final inference model
│   └── results/          # Evaluation results
├── src/digitvision/
│   ├── ml/               # ML pipeline
│   └── backend/          # FastAPI application
├── frontend/             # React application
├── tests/                # Automated Python tests
├── scripts/              # Utility scripts
├── docs/                 # Technical documentation
├── Dockerfile
├── compose.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting Started

### Run with Docker (Recommended)

Prerequisites:

- Git
- Docker
- Docker Compose

Clone the repository and navigate to the project directory.

Build and start the application:

```bash
docker compose up --build -d
```

Open http://localhost:8080 in your browser.

Check container status:

```bash
docker compose ps
```

Stop the application:

```bash
docker compose down
```

### Local Development

Prerequisites:

- Python 3.12
- uv
- Node.js 24
- pnpm

#### Backend

Install dependencies for CPU:

```bash
uv sync --extra cpu
```

Alternatively, for CUDA 12.8 GPU support:

```bash
uv sync --extra cu128
```

Start the backend:

```bash
uv run --no-sync uvicorn digitvision.backend.main:app --reload
```

Backend: http://localhost:8000

API documentation: http://localhost:8000/docs

#### Frontend

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Frontend: http://localhost:5173

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health status |
| GET | `/api/v1/model` | Model information |
| POST | `/api/v1/predict` | Predict a handwritten digit |

### Example Prediction

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@digit.png"
```

The response contains the predicted digit, confidence score and probabilities for all ten classes.

Supported image formats: PNG, JPEG and WEBP.

Maximum upload size: 5 MiB.

## Machine Learning

The ML development process is documented through three Jupyter notebooks:

| Notebook | Purpose |
|---|---|
| `01_exploration.ipynb` | Dataset exploration and preprocessing |
| `02_baseline_mlp.ipynb` | Baseline fully connected neural network |
| `03_cnn_experiments.ipynb` | CNN architecture experiments and optimization |

### Training

```bash
uv run --no-sync python -m digitvision.ml.train --download
```

### Evaluation

```bash
uv run --no-sync python -m digitvision.ml.evaluate \
  --model-path models/saved/digitvision_cnn.pth \
  --device cpu
```

The ML pipeline supports reproducible dataset splitting, normalization, data augmentation, checkpointing, model evaluation and inference.

## Testing and Code Quality

### Python

```bash
uv lock --check
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest
```

### Frontend

```bash
cd frontend
pnpm lint
pnpm format:check
pnpm typecheck
pnpm build
```

## CI/CD

GitHub Actions workflows automate:

- Python dependency lock file validation.
- Python linting, formatting, type checking and testing.
- Frontend linting, formatting, type checking and production builds.
- Docker image builds and container smoke tests.
- Version-based Docker image publishing to GitHub Container Registry.

## Documentation

- [Architecture](docs/architecture.md)
- [Dataset](docs/dataset.md)
- [Experiments](docs/experiments.md)
- [Model Card](docs/model_card.md)
- [API Reference](docs/api.md)
- [Project Roadmap](docs/roadmap.md)

## Limitations

- The model is designed to recognize individual handwritten digits.
- Images containing multiple digits, complex backgrounds or non-digit objects may produce incorrect predictions.
- Prediction confidence is not a calibrated measure of certainty.
- MNIST test accuracy does not necessarily represent accuracy on real-world uploaded images.

## Acknowledgements

- MNIST handwritten digit dataset.
- PyTorch and Torchvision.
- FastAPI.
- React and shadcn/ui.

## Author

Siva Surya Teja Meka
