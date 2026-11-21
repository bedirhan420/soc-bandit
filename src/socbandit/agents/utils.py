"""Ajanlar için ortak yardımcılar."""
from __future__ import annotations

import numpy as np

from socbandit.core.types import FloatArray, IntArray


def top_k_indices(scores: FloatArray, k: int, rng: np.random.Generator) -> IntArray:
    """En yüksek k skorun indeksleri; eşitlikler rng ile rastgele kırılır (yanlılık önlenir)."""
    perm = rng.permutation(len(scores))
    order = np.argsort(-scores[perm], kind="stable")[:k]
    return perm[order].astype(np.int64)
