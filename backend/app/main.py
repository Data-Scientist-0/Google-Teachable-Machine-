"""
TeachableMachine API — FastAPI application entry point.

Startup sequence
----------------
1. Create required directories
2. Warm-up MobileNetV3 feature extractor (loads pretrained weights once)
3. Register API router with all routes
4. Configure CORS middleware

Endpoints exposed
-----------------
POST /upload-sample    — upload training images
GET  /dataset/status   — inspect dataset
DELETE /dataset/class/{name}  — remove a class

POST /train            — train classifier on current dataset
GET  /model/status     — check model availability

POST /predict          — classify an image
GET  /health           — liveness probe
GET  /docs             — Swagger UI (debug only)
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import api_router
from app.core.config import settings
from app.ml.feature_extractor import get_feature_extractor, get_device
from app.schemas import HealthResponse
from app.utils.file_utils import count_images_per_class, model_artifacts_exist

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan handler.

    On startup  → warm up feature extractor (avoids cold-start on first request).
    On shutdown → nothing special needed (no background threads to cancel).
    """
    logger.info("=== TeachableMachine API starting up ===")
    logger.info("Dataset dir  : %s", settings.DATASET_DIR)
    logger.info("Model dir    : %s", settings.MODEL_DIR)

    # Warm up MobileNetV3 — download pretrained weights if not cached
    t0 = time.perf_counter()
    device = get_device()
    extractor = get_feature_extractor(str(device))
    elapsed = time.perf_counter() - t0
    logger.info("Feature extractor ready (device=%s, %.2fs)", device, elapsed)

    yield   # Application runs here

    logger.info("=== TeachableMachine API shutting down ===")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Google Teachable Machine clone — decoupled FastAPI backend. "
            "Train custom image classifiers via transfer learning (MobileNetV3 + LogisticRegression)."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # CORS — allow Streamlit frontend (and everything in dev)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API routes
    application.include_router(api_router)

    # Health endpoint
    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Liveness probe",
    )
    def health() -> HealthResponse:
        classes = sorted(count_images_per_class().keys())
        return HealthResponse(
            status="ok",
            version=settings.APP_VERSION,
            model_ready=model_artifacts_exist(),
            dataset_classes=classes,
        )

    # Global exception handler — never leak tracebacks to clients
    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected internal error occurred.", "error_type": type(exc).__name__},
        )

    return application


# ---------------------------------------------------------------------------
# Module-level app instance (consumed by Uvicorn / Docker)
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# Local dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level="info",
    )
