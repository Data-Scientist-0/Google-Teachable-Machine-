"""
Filesystem utility helpers.

Centralises all path manipulation, validation, and safe I/O so that
business-logic layers never touch the filesystem directly.
"""

from __future__ import annotations

import logging
import uuid
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------


def sanitize_class_name(name: str) -> str:
    """
    Strip unsafe characters from a class name and return a filesystem-safe slug.

    Rules
    -----
    - Lowercase
    - Replace spaces / hyphens with underscores
    - Keep only alphanumerics and underscores
    - Reject empty results

    Raises
    ------
    ValueError
        If the sanitised name is empty.
    """
    slug = name.strip().lower()
    slug = slug.replace(" ", "_").replace("-", "_")
    slug = "".join(c for c in slug if c.isalnum() or c == "_")
    if not slug:
        raise ValueError(f"Invalid class name '{name}': results in empty slug after sanitisation.")
    return slug


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_image_file(file: UploadFile) -> None:
    """
    Validate an uploaded file is a real, allowed image.

    Checks
    ------
    1. MIME type against allowlist
    2. File extension against allowlist

    Raises
    ------
    ValueError
        On any validation failure.
    """
    content_type = (file.content_type or "").lower()
    if content_type not in settings.ALLOWED_MIME_TYPES:
        raise ValueError(
            f"Unsupported content type '{content_type}'. "
            f"Allowed: {sorted(settings.ALLOWED_MIME_TYPES)}"
        )

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in settings.ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{suffix}'. "
            f"Allowed: {sorted(settings.ALLOWED_EXTENSIONS)}"
        )


def validate_image_bytes(data: bytes, filename: str = "") -> None:
    """
    Use Pillow to confirm raw bytes are a decodable image.
    Replaces the deprecated stdlib imghdr module (removed in Python 3.13).

    Raises
    ------
    ValueError
        If the bytes cannot be decoded as a valid image.
    """
    try:
        img = Image.open(BytesIO(data))
        img.verify()   # verify() checks headers without full decode — fast
    except (UnidentifiedImageError, Exception) as exc:
        raise ValueError(
            f"File '{filename}' does not appear to be a valid image "
            f"(Pillow validation failed: {exc})."
        ) from exc


# ---------------------------------------------------------------------------
# Filesystem operations
# ---------------------------------------------------------------------------


def ensure_class_dir(class_name: str) -> Path:
    """
    Create and return the dataset directory for *class_name*.
    Safe to call even if the directory already exists.
    """
    class_dir = settings.DATASET_DIR / class_name
    class_dir.mkdir(parents=True, exist_ok=True)
    return class_dir


def save_uploaded_image(data: bytes, class_name: str, original_filename: str) -> Path:
    """
    Write image bytes to datasets/<class_name>/<uuid><ext>.

    Uses UUID4 to guarantee no filename collisions.

    Returns
    -------
    Path
        The absolute path of the saved file.
    """
    class_dir = ensure_class_dir(class_name)
    ext = Path(original_filename).suffix.lower() or ".jpg"
    filename = f"{uuid.uuid4().hex}{ext}"
    dest = class_dir / filename
    dest.write_bytes(data)
    logger.debug("Saved image → %s", dest)
    return dest


def list_class_dirs() -> dict[str, Path]:
    """
    Scan the dataset root and return {class_name: directory_path} for every
    subdirectory that contains at least one image file.
    """
    if not settings.DATASET_DIR.exists():
        return {}

    result: dict[str, Path] = {}
    for entry in sorted(settings.DATASET_DIR.iterdir()):
        if not entry.is_dir():
            continue
        images = [
            f for f in entry.iterdir()
            if f.is_file() and f.suffix.lower() in settings.ALLOWED_EXTENSIONS
        ]
        if images:
            result[entry.name] = entry
    return result


def count_images_per_class() -> dict[str, int]:
    """Return {class_name: image_count} for every non-empty class directory."""
    return {
        name: sum(
            1 for f in path.iterdir()
            if f.is_file() and f.suffix.lower() in settings.ALLOWED_EXTENSIONS
        )
        for name, path in list_class_dirs().items()
    }


def list_images_in_class(class_dir: Path) -> list[Path]:
    """Return sorted list of image file paths inside *class_dir*."""
    return sorted(
        f for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in settings.ALLOWED_EXTENSIONS
    )


def model_artifacts_exist() -> bool:
    """Return True if all three model artifacts are present on disk."""
    return all(
        (settings.MODEL_DIR / fname).exists()
        for fname in [
            settings.CLASSIFIER_FILENAME,
            settings.LABEL_ENCODER_FILENAME,
            settings.METADATA_FILENAME,
        ]
    )


def get_artifact_path(filename: str) -> Path:
    """Return the full path for a named model artifact."""
    return settings.MODEL_DIR / filename
