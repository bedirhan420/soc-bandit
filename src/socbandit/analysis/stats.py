"""İstatistik: güven aralığı, eşleştirilmiş testler, çoklu karşılaştırma düzeltmesi, etki büyüklüğü."""
from __future__ import annotations

import numpy as np
from scipy import stats

from socbandit.core.types import FloatArray


def mean_ci(x: FloatArray, level: float = 0.95) -> tuple[float, float, float]:
    """(ortalama, alt, üst): seed'ler arası t-dağılımı güven aralığı."""
    x = np.asarray(x, dtype=float)
    n = x.size
    mean = float(x.mean())
    if n < 2:
        return mean, mean, mean
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def bootstrap_ci(x: FloatArray, level: float = 0.95, n_boot: int = 10_000,
                 rng: np.random.Generator | None = None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def paired_wilcoxon(a: FloatArray, b: FloatArray) -> float:
    """Aynı tohumlu (CRN) eşleştirilmiş Wilcoxon işaretli sıra testi, iki yönlü p-değeri."""
    if np.allclose(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), 0.0):
        return 1.0                                  # tüm farklar sıfır: Wilcoxon tanımsız, fark yok
    return float(stats.wilcoxon(a, b, alternative="two-sided").pvalue)


def holm_adjust(p_values: FloatArray) -> FloatArray:
    """Holm–Bonferroni düzeltilmiş p-değerleri (her araştırma sorusu ailesi için ayrı uygula)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def cohens_dz(a: FloatArray, b: FloatArray) -> float:
    """Eşleştirilmiş örnekler için etki büyüklüğü d_z = ort(fark) / sd(fark)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else 0.0


def cliffs_delta(a: FloatArray, b: FloatArray) -> float:
    """Parametrik olmayan etki büyüklüğü ∈ [-1, 1]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (a.size * b.size))
