"""FastAPI application for DigitVision."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from digitvision.backend.api.routes import api_router, health_router
from digitvision.backend.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    BackendConfig,
)
from digitvision.backend.services.predictor import PredictionService


def create_app(config: BackendConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    config = config if config is not None else BackendConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app.state.prediction_service = PredictionService(config)

        try:
            yield
        finally:
            del app.state.prediction_service

    app = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(api_router)

    return app


app = create_app()
