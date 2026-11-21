"""Saf (durumsuz) metrik fonksiyonları — birim testlenmesi kolay."""
from __future__ import annotations

import numpy as np

from socbandit.core.types import FloatArray


def gini(counts: FloatArray) -> float:
    """Gini katsayısı ∈ [0, (n-1)/n]; 0 = tam eşit maruziyet."""
    x = np.sort(np.asarray(counts, dtype=float))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2.0 * cum.sum() / cum[-1]) / n)


def one_minus_gini(counts: FloatArray) -> float:
    """İçerik maruziyeti çeşitliliği (form: 1 − Gini); yüksek = daha çeşitli."""
    return 1.0 - gini(counts)


def intra_list_diversity(vectors: FloatArray) -> float:
    """ILD: slate içindeki içerik çiftlerinin ortalama kosinüs UZAKLIĞI (k<2 ise 0)."""
    v = np.asarray(vectors, dtype=float)
    k = v.shape[0]
    if k < 2:
        return 0.0
    unit = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
    iu = np.triu_indices(k, 1)
    return float(np.mean(1.0 - (unit @ unit.T)[iu]))


def shannon_entropy(counts: FloatArray) -> float:
    p = np.asarray(counts, dtype=float)
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p[p > 0] / total
    return float(-(p * np.log(p)).sum())
