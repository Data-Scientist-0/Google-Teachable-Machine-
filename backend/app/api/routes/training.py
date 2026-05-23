"""
Training routes.

POST /train        — trigger full training pipeline
GET  /model/status — check if a trained model exists and return metadata
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas import TrainResponse, ModelStatusResponse
from app.services.training_service import TrainingService
from app.services.prediction_service import prediction_service
from app.utils.file_utils import model_artifacts_exist
from app.ml.classifier import ImageClassifier

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Training"])


def get_training_service() -> TrainingService:
    return TrainingService()


@router.post(
    "/train",
    response_model=TrainResponse,
    status_code=status.HTTP_200_OK,
    summary="Train image classifier",
    description=(
        "Scans the dataset directory, extracts MobileNetV3-Small embeddings for all images, "
        "trains a LogisticRegression classifier, and saves the artifacts to disk."
    ),
)
def train_model(
    service: TrainingService = Depends(get_training_service),
) -> TrainResponse:
    try:
        result = service.train()
        # Invalidate prediction cache so next inference loads fresh model
        prediction_service.invalidate_cache()
        return result

    except ValueError as exc:
        logger.warning("Training validation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        logger.error("Training runtime error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {exc}",
        ) from exc


@router.get(
    "/model/status",
    response_model=ModelStatusResponse,      # FIX: typed schema instead of bare dict
    summary="Check if a trained model is available",
    description="Returns model readiness flag and training metadata if a model exists.",
)
def model_status() -> ModelStatusResponse:
    ready = model_artifacts_exist()
    metadata: dict = {}
    if ready:
        try:
            clf = ImageClassifier.load()
            metadata = clf.get_metadata()
        except Exception as exc:
            logger.warning("Could not load classifier metadata: %s", exc)

    return ModelStatusResponse(model_ready=ready, metadata=metadata)
