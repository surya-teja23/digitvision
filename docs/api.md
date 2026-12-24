# DigitVision API

## Overview

The DigitVision API provides handwritten digit recognition using a trained PyTorch CNN. It is built with FastAPI and exposes endpoints for health monitoring, model information and image-based predictions.

## Base URL

Local development: `http://localhost:8000`

API version: `0.1.0`

API prefix: `/api/v1`

## Running the Backend

```bash
uv sync --locked
uv run uvicorn digitvision.backend.main:app --reload
```

The trained model artifact must be available before starting the application.

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health and model readiness |
| GET | `/api/v1/model` | Loaded model information |
| POST | `/api/v1/predict` | Handwritten digit recognition |

### Health Check

`GET /health`

Successful response — `200 OK`:

```json
{
    "status": "ok",
    "model_loaded": true
}
```

Unavailable service — `503 Service Unavailable`:

```json
{
    "status": "unavailable",
    "model_loaded": false
}
```

### Model Information

`GET /api/v1/model`

Example response — `200 OK`:

```json
{
    "model_name": "MNISTCNN",
    "experiment_name": "cnn_05b_augmented",
    "device": "cpu",
    "input_shape": [1, 28, 28],
    "num_classes": 10,
    "class_labels": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "total_parameters": 436202
}
```

### Digit Prediction

`POST /api/v1/predict`

Content type: `multipart/form-data`

| Field | Type | Required |
|---|---|---|
| `file` | Image file | Yes |

Default image restrictions:

- Supported formats: PNG, JPEG and WEBP.
- Maximum file size: 5 MiB.
- Maximum pixel count: 16,777,216.
- Images should contain a single handwritten digit.

Example request:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
    -F "file=@digit.png"
```

Illustrative response — `200 OK`:

```json
{
    "digit": 7,
    "confidence": 0.982,
    "probabilities": {
        "0": 0.001,
        "1": 0.004,
        "2": 0.002,
        "3": 0.001,
        "4": 0.002,
        "5": 0.001,
        "6": 0.001,
        "7": 0.982,
        "8": 0.002,
        "9": 0.004
    }
}
```

Confidence and probabilities range from 0 to 1. Probability keys are serialized as strings in JSON.

## Error Handling

| Status Code | Description |
|---|---|
| 400 | Empty, invalid or corrupted image |
| 404 | Endpoint not found |
| 405 | HTTP method not allowed |
| 413 | File size or image pixel limit exceeded |
| 415 | Unsupported image format |
| 422 | Request validation failure or no digit detected |
| 503 | Prediction service unavailable |

Example application error:

```json
{
    "detail": "Uploaded file is not a valid image."
}
```

FastAPI request validation errors may contain a structured list in the `detail` field instead of a string.

## Configuration

Environment variables can be configured through the project-level `.env` file.

| Variable | Default |
|---|---|
| `DIGITVISION_MODEL_PATH` | `models/saved/digitvision_cnn.pth` |
| `DIGITVISION_DEVICE` | `cpu` |
| `DIGITVISION_ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` |

## Model Lifecycle

- The model is loaded during application startup.
- Each application worker maintains its own model instance.
- The model operates in evaluation mode.
- Predictions execute using PyTorch inference mode.
- The prediction service is reused across requests.
- Application startup fails if the model cannot be loaded.

## Interactive Documentation

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI schema: `http://localhost:8000/openapi.json`

## Testing

```bash
uv run pytest tests/backend/ -v
```

Backend tests use temporary model artifacts, synthetic images and FastAPI TestClient. GPU access and model retraining are not required.

## Current Limitations

- Recognition is limited to individual digits from 0 to 9.
- Multiple-digit recognition is not supported.
- Predictions may be unreliable for complex backgrounds or unfamiliar handwriting.
- Arbitrary non-digit images may still produce digit predictions.
- Confidence scores are softmax probabilities and are not calibrated estimates of correctness.
- Authentication and rate limiting are not currently implemented.
- Deployment-level request size limits should be configured before public exposure.
