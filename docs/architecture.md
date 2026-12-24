# DigitVision — System Architecture

## 1. Overview

DigitVision is a handwritten digit recognition application built using PyTorch, FastAPI and a frontend application.

The system consists of three primary components:

1. **Machine Learning Component:** Handles dataset loading, preprocessing, model development, training, evaluation and inference.
2. **Backend Component:** Provides an HTTP API using FastAPI and connects frontend requests to the trained ML model.
3. **Frontend Component:** Allows users to draw or upload handwritten digits and view prediction results.

The application uses a trained CNN model to classify handwritten digits into one of ten classes (0–9).

---

## 2. High-Level Architecture

```text
                    USER
                     |
                     v
          +----------------------+
          |      FRONTEND        |
          |                      |
          |  Draw a digit        |
          |  Upload an image     |
          |  Display prediction  |
          +----------------------+
                     |
                     | HTTP Request
                     | Image Upload
                     v
          +----------------------+
          |    FASTAPI BACKEND   |
          |                      |
          |  API Routes          |
          |  Request Validation  |
          |  Prediction Service  |
          +----------------------+
                     |
                     | Prediction Request
                     v
          +----------------------+
          |   ML INFERENCE       |
          |                      |
          |  Image Preprocessing |
          |  Model Loading       |
          |  CNN Prediction      |
          |  Confidence          |
          +----------------------+
                     |
                     v
          +----------------------+
          |   TRAINED CNN MODEL  |
          |                      |
          |  PyTorch             |
          |  Saved Model Weights |
          +----------------------+
                     |
                     v
          Predicted Digit + Confidence
                     |
                     v
                  FRONTEND
```

The frontend communicates with the backend through HTTP. The backend uses the ML inference module to obtain predictions.

The model is trained separately from the API request lifecycle.

---

## 3. Machine Learning Architecture

The ML component is responsible for developing and maintaining the handwritten digit recognition model.

It is located in:

```text
src/digitvision/ml/
```

### 3.1 Dataset Loading

File: `dataset.py`

Responsibilities:

- Load the MNIST dataset using torchvision.
- Access training and test datasets.
- Configure dataset transformations.
- Provide datasets to PyTorch DataLoaders.

MNIST contains:

- 28 × 28 pixel images.
- One grayscale channel.
- Ten possible classes (0–9).

### 3.2 Preprocessing

File: `preprocess.py`

Responsibilities:

- Convert images into the required tensor format.
- Normalize pixel values.
- Apply any required transformations.
- Ensure consistent preprocessing during training and inference.

An important requirement is that the preprocessing used during inference must be compatible with the preprocessing used during training.

### 3.3 Model Architecture

File: `model.py`

Responsibilities:

- Define neural network architectures.
- Define CNN architectures.
- Specify layers, activation functions and pooling operations.
- Produce class scores for ten digit classes.

The model receives an image tensor and produces ten output scores, one for each digit class.

### 3.4 Training

File: `train.py`

Responsibilities:

- Configure the training process.
- Perform forward propagation.
- Calculate loss.
- Perform backpropagation.
- Update model parameters.
- Track training progress.
- Save checkpoints.

Training will use PyTorch and support GPU acceleration when available.

### 3.5 Evaluation

File: `evaluate.py`

Responsibilities:

- Evaluate trained models on validation or test datasets.
- Calculate classification metrics.
- Generate confusion matrices.
- Analyze incorrect predictions.
- Compare model performance.

Metrics may include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### 3.6 Inference

File: `inference.py`

Responsibilities:

- Load a trained model.
- Prepare an input image.
- Run the model in evaluation mode.
- Obtain class scores and probabilities.
- Return the predicted digit and confidence.

Inference must not perform model training.

---

## 4. Backend Architecture

The backend is responsible for exposing the trained ML model through an HTTP API.

It is located in:

```text
src/digitvision/backend/
```

### 4.1 Application Entry Point

File: `main.py`

Responsibilities:

- Create the FastAPI application.
- Configure application lifecycle.
- Register API routers.
- Configure application-level settings.

### 4.2 API Routes

File: `api/routes.py`

Responsibilities:

- Define prediction endpoints.
- Accept uploaded image files.
- Validate incoming requests.
- Call the prediction service.
- Return prediction responses.

API routes should contain HTTP-related logic, not model training or complex prediction logic.

### 4.3 Schemas

File: `schemas/prediction.py`

Responsibilities:

- Define request and response schemas.
- Validate structured data.
- Maintain consistent API response formats.

### 4.4 Prediction Service

File: `services/predictor.py`

Responsibilities:

- Connect the backend to ML inference.
- Receive validated image input.
- Invoke the inference functionality.
- Return prediction results to API routes.

The prediction service acts as the boundary between the backend and ML components.

---

## 5. Frontend Architecture

The frontend will provide the user interface for DigitVision.

Its framework has not yet been selected.

The frontend will eventually provide the following functionality:

### 5.1 Digit Drawing

- Display a drawing canvas.
- Allow users to draw digits using a mouse or touch input.
- Provide a clear/reset option.

### 5.2 Image Upload

- Allow users to upload an image.
- Validate supported image formats.
- Display the selected image.

### 5.3 Prediction

- Send the image to the FastAPI backend.
- Handle loading and error states.
- Display the predicted digit.
- Display prediction confidence.

The frontend must not contain the ML model itself. Predictions are performed by the backend using the trained PyTorch model.

---

## 6. Application Data Flow

The expected prediction workflow is:

1. The user draws or uploads a handwritten digit.
2. The frontend prepares the image for submission.
3. The frontend sends an HTTP request containing the image.
4. FastAPI receives the request.
5. The API validates the uploaded image.
6. The prediction service passes the image to the ML inference module.
7. The inference module preprocesses the image.
8. The trained CNN processes the image.
9. The model produces scores for the ten digit classes.
10. The inference module determines the predicted digit and confidence.
11. The backend returns the prediction response.
12. The frontend displays the result.

### Prediction Pipeline

```text
Input Image
    |
    v
Image Validation
    |
    v
Image Preprocessing
    |
    v
Tensor Conversion
    |
    v
CNN Model
    |
    v
Class Scores (10 classes)
    |
    v
Softmax Probabilities
    |
    v
Predicted Digit + Confidence
```

The preprocessing pipeline must handle differences between user-uploaded images and MNIST images, including image dimensions, grayscale conversion, foreground/background polarity and normalization.

The exact preprocessing steps will be documented and implemented consistently for training and inference.

---

## 7. Model Training and Model Serving

Training and prediction are separate workflows.

### 7.1 Training Workflow

```text
MNIST Dataset
     |
     v
Data Preprocessing
     |
     v
DataLoader
     |
     v
CNN Model
     |
     v
Training Loop
     |
     v
Model Evaluation
     |
     v
Save Model Weights
     |
     v
models/saved/
```

Training is performed independently of the FastAPI application.

### 7.2 Inference Workflow

```text
User Image
     |
     v
FastAPI
     |
     v
Prediction Service
     |
     v
Load Trained Model
     |
     v
Preprocessing
     |
     v
Model Prediction
     |
     v
Prediction Response
```

The backend loads the selected trained model and uses it for predictions.

The model should be loaded once during application startup or through an appropriate application lifecycle mechanism, rather than reloaded for every request.

---

## 8. Model Storage

Model files are stored under:

```text
models/
├── checkpoints/
└── saved/
```

### Checkpoints

`models/checkpoints/` stores intermediate training checkpoints.

These may include:

- Model state.
- Optimizer state.
- Epoch information.
- Training metadata.

### Saved Models

`models/saved/` stores selected trained models intended for evaluation or inference.

The preferred PyTorch model persistence approach is saving and loading model state dictionaries.

The model architecture and its configuration must be available when loading the weights.

Model files should not be committed to Git unless explicitly required.

---

## 9. Data Storage

Dataset files are stored under:

```text
data/
├── raw/
│   └── MNIST/
│       └── raw/
└── processed/
```

### Raw Data

Contains the original downloaded MNIST dataset files.

Raw data must not be modified.

### Processed Data

Contains derived or transformed datasets when persistent processed data is necessary.

Preprocessing performed dynamically through torchvision transforms does not necessarily require storing another copy of the dataset.

---

## 10. Testing Architecture

Automated tests are stored under:

```text
tests/
├── ml/
└── backend/
```

### ML Tests

Test:

- Dataset loading.
- Preprocessing.
- Tensor dimensions.
- Model output shapes.
- Inference behavior.
- Model persistence where appropriate.

### Backend Tests

Test:

- Application startup.
- API endpoints.
- Request validation.
- Image upload handling.
- Prediction service integration.
- Error responses.

Tests should be implemented as their corresponding functionality is developed.

---

## 11. Containerization Architecture

Docker will be used to containerize the application.

The intended deployment architecture is:

```text
             USER
               |
               v
         +-----------+
         | FRONTEND  |
         +-----------+
               |
               | HTTP
               v
         +-----------+
         | BACKEND   |
         | FASTAPI   |
         +-----------+
               |
               v
         +-----------+
         | PYTORCH   |
         | INFERENCE |
         +-----------+
               |
               v
         MODEL WEIGHTS
```

The root `compose.yaml` will eventually orchestrate the frontend and backend services.

The root `Dockerfile` is intended for the backend.

A separate frontend Dockerfile may be added once the frontend technology is selected.

Model weights should be made available to the backend through an appropriate image or volume strategy.

Training and GPU configuration will be handled separately from production inference where appropriate.

---

## 12. Architectural Principles

The following principles should guide future development:

1. **Separation of concerns:** Each module should have a clear responsibility.
2. **Reusability:** ML functionality should be reusable by notebooks, scripts and the backend.
3. **Consistency:** Training and inference must use compatible preprocessing.
4. **Maintainability:** Keep modules small and organized.
5. **Testability:** Important functionality should be independently testable.
6. **Reproducibility:** Record experiment configurations and model results.
7. **Scalability:** Keep the architecture flexible enough for future improvements.
8. **Simplicity:** Avoid unnecessary abstractions and premature optimization.

---

## 13. Current Implementation Status

This document describes the target architecture, not a claim that every component is already implemented.

Implementation will follow the project roadmap.

The following decisions are established:

- Python package shared by ML and backend.
- PyTorch for model development.
- MNIST as the initial dataset.
- FastAPI for the backend.
- Separate training and inference workflows.
- One Python environment managed through uv.
- Docker for eventual containerization.

The frontend framework and final deployment configuration remain undecided.

Update this document whenever an agreed architectural decision changes.
