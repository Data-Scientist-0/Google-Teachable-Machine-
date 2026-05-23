"""
Prediction routes.

POST /predict — classify a single image
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.schemas import PredictionResponse
from app.services.prediction_service import prediction_service
from app.utils.file_utils import validate_image_file

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict class for an image",
    description=(
        "Accepts a single image file, extracts MobileNetV3 features, "
        "and returns the predicted class with confidence and full probability distribution."
    ),
)
async def predict(
    file: UploadFile = File(..., description="Image to classify"),
) -> PredictionResponse:
    # Guard: model must exist
    if not prediction_service.is_model_ready():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No trained model found. "
                "Upload training images and call POST /train first."
            ),
        )

    # Validate file type before reading bytes
    try:
        validate_image_file(file)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        return await prediction_service.predict(image_bytes)

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        logger.warning("Invalid prediction image: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image: {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed unexpectedly: {exc}",
        ) from exc
