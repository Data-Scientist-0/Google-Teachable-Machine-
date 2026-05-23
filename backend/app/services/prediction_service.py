"""
Prediction service — loads trained artifacts and runs inference.

Design notes
------------
- The ImageClassifier is loaded lazily on first prediction call and cached.
- Cache is invalidated whenever a new model is saved (POST /train response
  triggers a cache clear via `invalidate_cache()`).
- Feature extractor singleton is reused from `get_feature_extractor()`.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from app.ml.classifier import ImageClassifier
from app.ml.feature_extractor import get_feature_extractor, get_device
from app.schemas import PredictionResponse
from app.utils.file_utils import model_artifacts_exist
from app.utils.preprocessing import load_image_from_bytes, preprocess_image

logger = logging.getLogger(__name__)


class PredictionService:
    """Manages model loading and single-image inference."""

    def __init__(self) -> None:
        self._classifier: Optional[ImageClassifier] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def predict(self, image_bytes: bytes) -> PredictionResponse:
        """
        Run inference on raw image bytes.

        Steps
        -----
        1. Load + validate image from bytes
        2. Apply canonical preprocessing → tensor
        3. Extract MobileNetV3 embedding
        4. Run LogisticRegression → class probabilities
        5. Return structured response

        Raises
        ------
        FileNotFoundError
            If no trained model exists on disk.
        ValueError
            If image bytes are invalid / undecodable.
        """
        if not model_artifacts_exist():
            raise FileNotFoundError(
                "No trained model found. Please train the model first via POST /train."
            )

        classifier = self._get_classifier()
        device = get_device()
        extractor = get_feature_extractor(str(device))

        # Image → tensor
        img = load_image_from_bytes(image_bytes)
        tensor = preprocess_image(img).to(device)   # (1, 3, 224, 224)

        # Tensor → embedding
        with torch.no_grad():
            feature_vector: np.ndarray = extractor(tensor).cpu().numpy()[0]   # (960,)

        # Embedding → prediction
        result = classifier.predict(feature_vector)

        return PredictionResponse(
            prediction=result["prediction"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
        )

    def invalidate_cache(self) -> None:
        """
        Drop cached classifier so the next prediction call reloads from disk.
        Call this immediately after a successful training run.
        """
        self._classifier = None
        logger.info("Prediction cache invalidated — classifier will reload on next call.")

    def is_model_ready(self) -> bool:
        """Return True if model artifacts exist on disk."""
        return model_artifacts_exist()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_classifier(self) -> ImageClassifier:
        """Lazy-load classifier with in-process cache."""
        if self._classifier is None:
            logger.info("Loading classifier from disk…")
            self._classifier = ImageClassifier.load()
        return self._classifier


# Module-level singleton shared by all routes
prediction_service = PredictionService()
