"""Ortak rastgele sayı bandı (CRN) ve kullanıcı geliş çizelgesi."""
from __future__ import annotations

import numpy as np

from socbandit.core.types import FloatArray, IntArray


class NoiseTape:
    """U[t, içerik] ∈ (0,1): aynı tohumda tüm ajanlar aynı içerik için aynı gürültüyü görür."""

    def __init__(self, horizon: int, n_items: int, rng: np.random.Generator) -> None:
        self._u = rng.random((horizon, n_items))

    def uniforms(self, round_idx: int, arm_ids: IntArray) -> FloatArray:
        return np.asarray(self._u[round_idx, arm_ids], dtype=np.float64)


def build_arrivals(is_bot: np.ndarray, horizon: int, activity_multiplier: float,
                   rng: np.random.Generator) -> IntArray:
    """Her tur için etkileşen kullanıcıyı çizer; botların ağırlığı `activity_multiplier`."""
    w = np.where(is_bot, activity_multiplier, 1.0)
    return rng.choice(len(is_bot), size=horizon, p=w / w.sum()).astype(np.int64)
