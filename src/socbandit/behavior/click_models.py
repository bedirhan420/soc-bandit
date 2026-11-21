"""Tıklama modelleri (Strateji). Model sapması deneyi: doğrusal ↔ sigmoid."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import ClickModel
from socbandit.core.registries import CLICK_MODELS
from socbandit.core.types import FloatArray


def _cosine(interest: FloatArray, items: FloatArray) -> FloatArray:
    num = items @ interest
    den = np.linalg.norm(items, axis=1) * np.linalg.norm(interest)
    return num / np.clip(den, 1e-12, None)


@CLICK_MODELS.register("sigmoid")
class SigmoidClickModel(ClickModel):
    """p = σ(α·(cos(u,v) − τ)). Doğrusal LinUCB bu ortamda yanlış belirlenmiştir (misspecified)."""

    def __init__(self, alpha: float = 8.0, threshold: float = 0.90) -> None:
        self.alpha, self.threshold = alpha, threshold

    def prob(self, interest: FloatArray, item_vectors: FloatArray) -> FloatArray:
        z = self.alpha * (_cosine(interest, item_vectors) - self.threshold)
        return 1.0 / (1.0 + np.exp(-z))


@CLICK_MODELS.register("linear")
class LinearClickModel(ClickModel):
    """p = clip(a·cos(u,v) + b, 0, 1). LinUCB'nin doğru belirlendiği kontrol ortamı."""

    def __init__(self, scale: float = 0.8, offset: float = 0.0) -> None:
        self.scale, self.offset = scale, offset

    def prob(self, interest: FloatArray, item_vectors: FloatArray) -> FloatArray:
        return np.clip(self.scale * _cosine(interest, item_vectors) + self.offset, 0.0, 1.0)
