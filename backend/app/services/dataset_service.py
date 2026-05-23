"""
Dataset service — orchestrates image upload and dataset inspection.

This layer owns all dataset business logic.
API routes call this; they never touch the filesystem directly.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import UploadFile

from app.core.config import settings
from app.schemas import UploadSampleResponse, DatasetStatusResponse
from app.utils.file_utils import (
    sanitize_class_name,
    validate_image_file,
    validate_image_bytes,
    save_uploaded_image,
    list_class_dirs,
    count_images_per_class,
    list_images_in_class,
)

logger = logging.getLogger(__name__)


class DatasetService:
    """Handles all dataset management operations."""

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    async def upload_samples(
        self, class_name: str, files: list[UploadFile]
    ) -> UploadSampleResponse:
        """
        Validate and persist a batch of uploaded images for *class_name*.

        Steps
        -----
        1. Sanitise class name → safe filesystem slug
        2. For each file:
           a. Validate MIME type + extension
           b. Read bytes
           c. Validate magic bytes (imghdr)
           d. Save to datasets/<class_name>/<uuid>.ext
        3. Return structured response

        Raises
        ------
        ValueError
            On any validation failure (caller converts to HTTPException).
        """
        if not files:
            raise ValueError("No files provided in the upload request.")

        safe_name = sanitize_class_name(class_name)
        saved = 0
        errors: list[str] = []

        for file in files:
            try:
                validate_image_file(file)
                data = await file.read()
                if not data:
                    raise ValueError("File is empty.")
                validate_image_bytes(data, filename=file.filename or "")
                save_uploaded_image(data, safe_name, file.filename or "image.jpg")
                saved += 1
            except ValueError as exc:
                logger.warning("Skipping file '%s': %s", file.filename, exc)
                errors.append(f"{file.filename}: {exc}")

        if saved == 0:
            raise ValueError(
                f"No valid images were saved. Errors: {'; '.join(errors)}"
            )

        total = self._count_for_class(safe_name)
        msg = f"Saved {saved}/{len(files)} images."
        if errors:
            msg += f" Skipped {len(errors)} invalid file(s)."

        return UploadSampleResponse(
            status="success",
            class_name=safe_name,
            saved_count=saved,
            total_in_class=total,
            message=msg,
        )

    # ------------------------------------------------------------------
    # Dataset inspection
    # ------------------------------------------------------------------

    def get_dataset_status(self) -> DatasetStatusResponse:
        """Return current dataset statistics."""
        class_counts = count_images_per_class()
        classes = sorted(class_counts.keys())
        total = sum(class_counts.values())
        ready = len(classes) >= settings.MIN_CLASSES

        if not classes:
            msg = "No data uploaded yet. Upload images for at least 2 classes."
        elif not ready:
            msg = f"Need at least {settings.MIN_CLASSES} classes. Currently: {len(classes)}."
        else:
            msg = f"Dataset ready: {len(classes)} classes, {total} images."

        return DatasetStatusResponse(
            classes=classes,
            class_counts=class_counts,
            total_images=total,
            ready_to_train=ready,
            message=msg,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _count_for_class(self, class_name: str) -> int:
        dirs = list_class_dirs()
        if class_name not in dirs:
            return 0
        return len(list_images_in_class(dirs[class_name]))
