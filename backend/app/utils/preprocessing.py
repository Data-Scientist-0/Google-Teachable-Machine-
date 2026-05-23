"""
Image preprocessing pipeline.

This module is the SINGLE source of truth for all image transforms.
Training and prediction MUST both import from here to guarantee
identical preprocessing — drift between the two causes silent accuracy loss.
"""

from __future__ import annotations

import io
import logging
from typing import Union

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from app.core.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical transform — imported everywhere, never redefined
# ---------------------------------------------------------------------------

INFERENCE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(settings.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=settings.IMAGENET_MEAN,
            std=settings.IMAGENET_STD,
        ),
    ]
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def load_image_from_bytes(data: bytes) -> Image.Image:
    """
    Safely decode raw bytes into an RGB PIL Image.

    Raises
    ------
    ValueError
        If the bytes cannot be decoded as a valid image.
    """
    try:
        img = Image.open(io.BytesIO(data))
        img.load()                     # force full decode — catches truncated files
        return img.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Corrupted or unsupported image: {exc}") from exc


def load_image_from_path(path: Union[str, "Path"]) -> Image.Image:  # noqa: F821
    """Load and RGB-convert an image from disk."""
    try:
        img = Image.open(path)
        img.load()
        return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Cannot open image at {path}: {exc}") from exc


def preprocess_image(img: Image.Image) -> torch.Tensor:
    """
    Apply the canonical transform to a PIL Image.

    Returns a (1, C, H, W) float tensor ready for the feature extractor.
    """
    tensor = INFERENCE_TRANSFORM(img)           # shape: (C, H, W)
    return tensor.unsqueeze(0)                  # → (1, C, H, W)


def preprocess_bytes(data: bytes) -> torch.Tensor:
    """Convenience wrapper: bytes → tensor."""
    img = load_image_from_bytes(data)
    return preprocess_image(img)


def extract_features_from_tensor(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    Run a forward pass through *model* and return a 1-D numpy feature vector.

    Parameters
    ----------
    model:
        Feature extractor (backbone with head removed). Must already be on *device*.
    tensor:
        (1, C, H, W) input tensor — will be moved to *device* automatically.
    device:
        Target torch device.
    """
    model.eval()
    with torch.no_grad():
        tensor = tensor.to(device)
        features = model(tensor)                # (1, feature_dim)
        features = features.squeeze(0)          # (feature_dim,)
    return features.cpu().numpy()
