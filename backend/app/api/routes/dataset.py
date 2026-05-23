"""
Dataset routes.

POST /upload-sample   — upload images for a class
GET  /dataset/status  — inspect current dataset
DELETE /dataset/class/{class_name} — remove a class (bonus endpoint)
"""

from __future__ import annotations

import logging
import shutil

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.config import settings
from app.schemas import UploadSampleResponse, DatasetStatusResponse
from app.services.dataset_service import DatasetService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Dataset"])


def get_dataset_service() -> DatasetService:
    return DatasetService()


@router.post(
    "/upload-sample",
    response_model=UploadSampleResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload images for a class",
    description=(
        "Upload one or more images and associate them with a named class. "
        "The class directory is created automatically."
    ),
)
async def upload_sample(
    class_name: str = Form(..., min_length=1, max_length=64, description="Class label"),
    files: list[UploadFile] = File(..., description="One or more image files"),
    service: DatasetService = Depends(get_dataset_service),
) -> UploadSampleResponse:
    if not class_name.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="class_name must not be blank.",
        )
    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one file is required.",
        )

    try:
        return await service.upload_samples(class_name.strip(), files)
    except ValueError as exc:
        logger.warning("Upload validation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get(
    "/dataset/status",
    response_model=DatasetStatusResponse,
    summary="Get dataset statistics",
)
def dataset_status(
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetStatusResponse:
    return service.get_dataset_status()


@router.delete(
    "/dataset/class/{class_name}",
    summary="Delete all images for a class",
    status_code=status.HTTP_200_OK,
)
def delete_class(class_name: str) -> dict:
    """Remove the entire directory for *class_name* from the dataset."""
    from app.utils.file_utils import sanitize_class_name

    try:
        safe_name = sanitize_class_name(class_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    class_dir = settings.DATASET_DIR / safe_name
    if not class_dir.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Class '{safe_name}' not found in dataset.",
        )

    shutil.rmtree(class_dir)
    logger.info("Deleted class directory: %s", class_dir)
    return {"status": "success", "message": f"Class '{safe_name}' deleted."}
