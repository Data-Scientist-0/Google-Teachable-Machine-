"""
Training service — orchestrates the full ML training pipeline.

Pipeline
--------
1. Scan dataset directory → detect classes
2. Validate: ≥ 2 classes, ≥ 1 image per class
3. Load and preprocess all images
4. Extract MobileNetV3 embeddings (batched for speed)
5. Train LogisticRegression classifier
6. Persist artifacts to disk
7. Return structured metrics
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from app.core.config import settings
from app.ml.feature_extractor import get_feature_extractor, get_device
from app.ml.classifier import ImageClassifier
from app.schemas import TrainResponse
from app.utils.file_utils import list_class_dirs, list_images_in_class
from app.utils.preprocessing import load_image_from_path, preprocess_image

logger = logging.getLogger(__name__)

# Batch size for feature extraction — tune to available RAM/VRAM
BATCH_SIZE = 32


class TrainingService:
    """Manages the end-to-end model training lifecycle."""

    def train(self) -> TrainResponse:
        """
        Execute the full training pipeline.

        Returns
        -------
        TrainResponse
            Structured training result with metrics.

        Raises
        ------
        ValueError
            If the dataset is not ready for training.
        RuntimeError
            On unexpected ML errors.
        """
        logger.info("=== Training pipeline started ===")

        # 1. Discover dataset
        class_dirs = list_class_dirs()
        if len(class_dirs) < settings.MIN_CLASSES:
            raise ValueError(
                f"Need at least {settings.MIN_CLASSES} classes to train. "
                f"Found: {list(class_dirs.keys()) or 'none'}."
            )

        # 2. Build (features, labels) arrays
        device = get_device()
        extractor = get_feature_extractor(str(device))

        all_features: list[np.ndarray] = []
        all_labels: list[str] = []
        class_counts: dict[str, int] = {}

        for class_name, class_dir in class_dirs.items():
            image_paths = list_images_in_class(class_dir)
            if not image_paths:
                logger.warning("Class '%s' has no images — skipping.", class_name)
                continue

            logger.info("Extracting features for class '%s' (%d images)…", class_name, len(image_paths))
            class_features = self._extract_class_features(extractor, image_paths, device)
            all_features.append(class_features)
            all_labels.extend([class_name] * len(image_paths))
            class_counts[class_name] = len(image_paths)

        if len(class_counts) < settings.MIN_CLASSES:
            raise ValueError(
                f"After filtering empty classes, only {len(class_counts)} class(es) remain. "
                f"Need at least {settings.MIN_CLASSES}."
            )

        X = np.vstack(all_features)       # (N, feature_dim)
        logger.info("Feature matrix shape: %s", X.shape)

        # 3. Train classifier
        classifier = ImageClassifier()
        metrics = classifier.fit(X, all_labels, class_counts)

        # 4. Persist
        classifier.save()

        logger.info("=== Training pipeline complete ===")

        return TrainResponse(
            status="success",
            classes=metrics["classes"],
            class_counts=class_counts,
            total_samples=metrics["total_samples"],
            train_accuracy=metrics["train_accuracy"],
            message=(
                f"Model trained successfully on {metrics['total_samples']} images "
                f"across {len(metrics['classes'])} classes. "
                f"Training accuracy: {metrics['train_accuracy']}%"
            ),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_class_features(
        self,
        extractor,
        image_paths: list[Path],
        device: torch.device,
    ) -> np.ndarray:
        """
        Extract embeddings for all images in a single class.
        Processes images in batches of BATCH_SIZE.
        Corrupt / unreadable images are skipped with a warning.

        Returns (N_valid, feature_dim) numpy array.
        """
        tensors: list[torch.Tensor] = []
        for path in image_paths:
            try:
                img = load_image_from_path(path)
                t = preprocess_image(img)   # (1, 3, 224, 224)
                tensors.append(t)
            except ValueError as exc:
                logger.warning("Skipping corrupt image %s: %s", path.name, exc)

        if not tensors:
            raise ValueError(f"All images in class directory '{image_paths[0].parent.name}' are corrupt.")

        features_list: list[np.ndarray] = []
        for i in range(0, len(tensors), BATCH_SIZE):
            batch_tensors = tensors[i: i + BATCH_SIZE]
            batch = torch.cat(batch_tensors, dim=0).to(device)   # (B, 3, 224, 224)
            with torch.no_grad():
                feats = extractor(batch)   # (B, 960)
            features_list.append(feats.cpu().numpy())

        return np.vstack(features_list)   # (N, 960)
