"""API routes for the DigitVision backend."""

from dataclasses import asdict
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)

from digitvision.backend.config import API_PREFIX
from digitvision.backend.schemas.prediction import (
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from digitvision.backend.services.predictor import (
    ImageTooLargeError,
    InvalidImageError,
    NoDigitDetectedError,
    PredictionService,
    UnsupportedImageFormatError,
)
from digitvision.ml.config import NUM_CHANNELS

health_router = APIRouter(tags=["Health"])
api_router = APIRouter(prefix=API_PREFIX)


def get_prediction_service(request: Request) -> PredictionService:
    """Retrieve the initialized prediction service."""

    service = getattr(request.app.state, "prediction_service", None)

    if not isinstance(service, PredictionService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is unavailable.",
        )

    return service


PredictionServiceDependency = Annotated[
    PredictionService,
    Depends(get_prediction_service),
]


@health_router.get("/health")
def health(
    request: Request,
    response: Response,
) -> HealthResponse:
    """Check application health and model readiness."""

    service = getattr(request.app.state, "prediction_service", None)
    model_loaded = isinstance(service, PredictionService)

    if not model_loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if model_loaded else "unavailable",
        model_loaded=model_loaded,
    )


@api_router.get("/model", tags=["Model"])
def get_model(
    service: PredictionServiceDependency,
) -> ModelInfoResponse:
    """Return information about the loaded model."""

    predictor = service.predictor

    total_parameters: int = sum(
        parameter.numel() for parameter in predictor.model.parameters()
    )

    return ModelInfoResponse(
        model_name=predictor.model_name,
        experiment_name=predictor.experiment_name,
        device=str(predictor.device),
        input_shape=(
            NUM_CHANNELS,
            predictor.image_size,
            predictor.image_size,
        ),
        num_classes=len(predictor.class_labels),
        class_labels=list(predictor.class_labels),
        total_parameters=total_parameters,
    )


@api_router.post(
    "/predict",
    tags=["Prediction"],
    responses={
        400: {"description": "Invalid or corrupted image"},
        413: {"description": "Image exceeds size limits"},
        415: {"description": "Unsupported image format"},
        422: {"description": "Invalid input or no digit detected"},
        503: {"description": "Prediction service unavailable"},
    },
)
def predict(
    file: UploadFile,
    service: PredictionServiceDependency,
) -> PredictionResponse:
    """Recognize a handwritten digit from an uploaded image."""

    try:
        result = service.predict(file.file)

    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except ImageTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc

    except UnsupportedImageFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc

    except NoDigitDetectedError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return PredictionResponse.model_validate(asdict(result))
