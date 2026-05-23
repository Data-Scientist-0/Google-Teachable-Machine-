"""
MobileNetV3-Small feature extractor.

Loads a pretrained MobileNetV3-Small, removes its classification head,
and exposes a clean API for extracting fixed-size embeddings.

Architecture facts (verified empirically on torchvision 0.18+):
- MobileNetV3-SMALL avgpool output: (B, 576)   ← we use this
- MobileNetV3-LARGE avgpool output: (B, 960)   ← different model

Why MobileNetV3-Small?
- Sub-100ms inference on CPU
- 576-dim embeddings: more than sufficient for LogisticRegression
- Ships with TorchVision pretrained weights
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

logger = logging.getLogger(__name__)


class FeatureExtractor(nn.Module):
    """
    MobileNetV3-Small backbone with classification head removed.

    Forward pass returns a (batch, 576) feature tensor suitable for
    downstream sklearn classifiers.

    BUG FIX: docstring previously stated 960-dim (Large variant). Small = 576.
    """

    def __init__(self, device: Optional[torch.device] = None) -> None:
        super().__init__()

        self.device = device or torch.device("cpu")

        # Load pretrained weights (downloaded on first run, cached afterwards)
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)

        # Keep features + avgpool, discard classifier head
        # MobileNetV3-Small: features → avgpool → classifier(576→1024→1000)
        # After avgpool, shape is (B, 576, 1, 1) → flatten → (B, 576)
        self.features = base.features          # Conv + InvertedResidual blocks
        self.avgpool = base.avgpool            # AdaptiveAvgPool2d(1) → (B, 576, 1, 1)

        # Freeze all weights — we are NOT fine-tuning
        for param in self.parameters():
            param.requires_grad = False

        self.eval()
        self.to(self.device)
        logger.info("FeatureExtractor ready on device=%s (output_dim=576)", self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (B, 3, 224, 224)

        Returns
        -------
        Tensor of shape (B, 576)
        """
        x = self.features(x)           # (B, 576, 7, 7)
        x = self.avgpool(x)            # (B, 576, 1, 1)
        x = torch.flatten(x, 1)       # (B, 576)
        return x

    def extract_batch(self, images: list[torch.Tensor]) -> np.ndarray:
        """
        Extract features for a list of (1, 3, 224, 224) tensors.

        Returns numpy array of shape (N, 576).
        """
        with torch.no_grad():
            batch = torch.cat(images, dim=0).to(self.device)   # (N, 3, 224, 224)
            feats = self.forward(batch)                        # (N, 576)
        return feats.cpu().numpy()


@lru_cache(maxsize=1)
def get_feature_extractor(device_str: str = "cpu") -> FeatureExtractor:
    """
    Module-level singleton — instantiated once, reused everywhere.

    Uses lru_cache on the string representation of the device to avoid
    re-loading the model on repeated calls.
    """
    device = torch.device(device_str)
    return FeatureExtractor(device=device)


def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
