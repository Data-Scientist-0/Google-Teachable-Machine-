"""
Pydantic v2 schemas for all API request / response models.

Keeping schemas in one file makes the contract easy to audit.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Dataset / Upload
# ---------------------------------------------------------------------------


class UploadSampleResponse(BaseModel):
    status: str = Field(..., description="'success' or 'error'")
    class_name: str = Field(..., description="Sanitised class name used for storage")
    saved_count: int = Field(..., ge=0, description="Number of images saved in this request")
    total_in_class: int = Field(..., ge=0, description="Total images for this class on disk")
    message: str


class DatasetStatusResponse(BaseModel):
    classes: list[str]
    class_counts: dict[str, int]
    total_images: int
    ready_to_train: bool
    message: str


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class TrainResponse(BaseModel):
    status: str
    classes: list[str]
    class_counts: dict[str, int]
    total_samples: int
    train_accuracy: float = Field(..., description="Training-set accuracy 0–100")
    message: str


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Predicted class label")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Confidence 0–100")
    probabilities: dict[str, float] = Field(
        ..., description="Per-class probability percentages"
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    # FIX BUG 3: suppress Pydantic's protected 'model_' namespace warning
    model_config = ConfigDict(protected_namespaces=())

    status: str
    version: str
    model_ready: bool
    dataset_classes: list[str]


# ---------------------------------------------------------------------------
# Model status (used in /model/status endpoint response)
# ---------------------------------------------------------------------------


class ModelStatusResponse(BaseModel):
    # FIX BUG 3: same fix — model_ready triggers protected namespace warning
    model_config = ConfigDict(protected_namespaces=())

    model_ready: bool
    metadata: dict


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    detail: str
    error_type: Optional[str] = None
