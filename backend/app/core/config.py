"""
Application configuration using Pydantic BaseSettings.
All environment variables and constants live here.

BUG FIX: Replaced inner `class Config` (Pydantic v1 style, deprecated)
         with `model_config = SettingsConfigDict(...)` (Pydantic v2 style).
"""

from pathlib import Path
from pydantic import ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # FIX: Pydantic v2 — use model_config instead of inner class Config
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        protected_namespaces=(),   # suppress model_ namespace warnings
    )

    # Application
    APP_NAME: str = "TeachableMachine API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS — allow Streamlit frontend
    ALLOWED_ORIGINS: list[str] = ["http://localhost:8501", "http://frontend:8501", "*"]

    # Paths (resolved from project root)
    BASE_DIR: Path = Path(__file__).resolve().parents[3]
    DATASET_DIR: Path = BASE_DIR / "datasets"
    MODEL_DIR: Path = BASE_DIR / "trained_models"

    # ML
    IMAGE_SIZE: tuple[int, int] = (224, 224)
    IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
    IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]
    # BUG FIX: MobileNetV3-Small avgpool output is 576-dim, NOT 960
    # 960 belongs to MobileNetV3-Large. Verified empirically.
    MOBILENET_FEATURE_DIM: int = 576
    MIN_CLASSES: int = 2
    MIN_IMAGES_PER_CLASS: int = 1

    # Saved artifact filenames
    CLASSIFIER_FILENAME: str = "classifier.pkl"
    LABEL_ENCODER_FILENAME: str = "label_encoder.pkl"
    METADATA_FILENAME: str = "metadata.json"

    # Allowed image MIME types
    ALLOWED_MIME_TYPES: set[str] = {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/gif",
    }
    ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


settings = Settings()

# Ensure required directories exist at import time
settings.DATASET_DIR.mkdir(parents=True, exist_ok=True)
settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
