"""
Sklearn LogisticRegression classifier wrapper.

Handles:
- Training on feature embeddings
- Persistence (save / load)
- Probability prediction with label decoding
"""

from __future__ import annotations

import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from app.core.config import settings
from app.utils.file_utils import get_artifact_path

logger = logging.getLogger(__name__)


class ImageClassifier:
    """
    Thin wrapper around sklearn LogisticRegression + LabelEncoder.

    Provides a clean domain API so the service layer never imports sklearn.
    """

    def __init__(self) -> None:
        self._classifier: Optional[LogisticRegression] = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._metadata: dict = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        features: np.ndarray,
        labels: list[str],
        class_counts: dict[str, int],
    ) -> dict:
        """
        Train the classifier.

        Parameters
        ----------
        features : (N, D) array of embeddings
        labels   : list of string class labels, length N
        class_counts : {class_name: image_count} for metadata

        Returns
        -------
        dict with training metrics
        """
        logger.info("Fitting classifier on %d samples, %d classes", len(labels), len(set(labels)))

        self._label_encoder = LabelEncoder()
        y = self._label_encoder.fit_transform(labels)

        # BUG FIX: solver='lbfgs' triggers SciPy >= 1.14 DeprecationWarning
        # (L-BFGS-B disp/iprint options). Switch to 'saga' which handles
        # multinomial natively with no scipy deprecation issues.
        self._classifier = LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="saga",
            multi_class="auto",
            random_state=42,
            verbose=0,
            n_jobs=-1,
        )
        self._classifier.fit(features, y)

        # Quick training-set accuracy (good proxy when dataset is tiny)
        y_pred = self._classifier.predict(features)
        train_acc = float(accuracy_score(y, y_pred))

        self._metadata = {
            "classes": list(self._label_encoder.classes_),
            "num_classes": int(len(self._label_encoder.classes_)),
            "total_samples": int(len(labels)),
            "class_counts": class_counts,
            "train_accuracy": round(train_acc * 100, 2),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info("Training complete — accuracy=%.2f%%", train_acc * 100)
        return {
            "classes": self._metadata["classes"],
            "total_samples": self._metadata["total_samples"],
            "train_accuracy": self._metadata["train_accuracy"],
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, feature_vector: np.ndarray) -> dict:
        """
        Predict class probabilities for a single feature vector.

        Parameters
        ----------
        feature_vector : (D,) or (1, D) numpy array

        Returns
        -------
        {
            "prediction": str,
            "confidence": float,        # 0–100
            "probabilities": {class: pct, ...}
        }
        """
        self._require_trained()

        vec = feature_vector.reshape(1, -1)
        proba = self._classifier.predict_proba(vec)[0]   # (num_classes,)
        classes: list[str] = list(self._label_encoder.classes_)

        prob_dict: dict[str, float] = {
            cls: round(float(p) * 100, 2)
            for cls, p in zip(classes, proba)
        }

        best_class = max(prob_dict, key=prob_dict.__getitem__)
        confidence = prob_dict[best_class]

        return {
            "prediction": best_class,
            "confidence": confidence,
            "probabilities": prob_dict,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist classifier, label encoder, and metadata to disk."""
        self._require_trained()

        clf_path = get_artifact_path(settings.CLASSIFIER_FILENAME)
        le_path = get_artifact_path(settings.LABEL_ENCODER_FILENAME)
        meta_path = get_artifact_path(settings.METADATA_FILENAME)

        with open(clf_path, "wb") as f:
            pickle.dump(self._classifier, f)

        with open(le_path, "wb") as f:
            pickle.dump(self._label_encoder, f)

        meta_path.write_text(json.dumps(self._metadata, indent=2))

        logger.info("Model artifacts saved → %s", settings.MODEL_DIR)

    @classmethod
    def load(cls) -> "ImageClassifier":
        """Load a previously saved classifier from disk."""
        clf_path = get_artifact_path(settings.CLASSIFIER_FILENAME)
        le_path = get_artifact_path(settings.LABEL_ENCODER_FILENAME)
        meta_path = get_artifact_path(settings.METADATA_FILENAME)

        for p in [clf_path, le_path, meta_path]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Model artifact not found: {p}. "
                    "Train the model first via POST /train."
                )

        instance = cls()

        with open(clf_path, "rb") as f:
            instance._classifier = pickle.load(f)

        with open(le_path, "rb") as f:
            instance._label_encoder = pickle.load(f)

        instance._metadata = json.loads(meta_path.read_text())
        logger.info("Model loaded — classes=%s", instance._metadata.get("classes"))
        return instance

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_metadata(self) -> dict:
        return self._metadata.copy()

    def _require_trained(self) -> None:
        if self._classifier is None or self._label_encoder is None:
            raise RuntimeError(
                "Classifier is not trained. Call .fit() or .load() first."
            )
