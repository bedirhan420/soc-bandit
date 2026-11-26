"""ResultStore.load_all çıktısını analiz için hazırlar: skaler özetler, ajan parametreleri, insan etiketleri."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _last(values: Any) -> float:
    return float(np.asarray(values, dtype=float)[-1])


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Eğrilerden son değerleri çıkarır; `agent` sütununu insan etiketiyle değiştirir; param_* sütunları ekler."""
    out = df.copy()
    if "meta_agent" in out:
        out["agent"] = out["meta_agent"]
    for curve, scalar in (("cum_regret", "regret_final"), ("cum_reward", "reward_final")):
        if curve in out:
            out[scalar] = out[curve].apply(_last)
    if "regret_final" in out:         # tur başı pişmanlık: farklı bot oranlarını karşılaştırmak için ZORUNLU
        rounds = out["genuine_rounds"] if "genuine_rounds" in out else out.get("meta_horizon")
        if rounds is not None:
            out["regret_rate"] = out["regret_final"] / rounds
    if "regret_final" in out and (out["agent"] == "random").any():
        # Rastgele ajana göre normalize regret: 1 = rastgele, 0 = oracle. Aynı koşul+tohumda aynı dünya (CRN)
        # olduğundan farklı ortamlar (ör. doğrusal ↔ sigmoid tıklama) arasında KARŞILAŞTIRILABİLİR.
        reference = out[out["agent"] == "random"].set_index(["condition", "seed"])["regret_final"]
        out["regret_norm"] = [
            regret / reference.get((condition, seed), np.nan)
            for regret, condition, seed in zip(out["regret_final"], out["condition"], out["seed"], strict=True)
        ]
    if "meta_agent_params" in out:
        keys = sorted({k for params in out["meta_agent_params"] for k in params})
        for key in keys:
            out[f"param_{key}"] = out["meta_agent_params"].apply(lambda params, k=key: params.get(k, np.nan))
    return out


def curve_matrix(group: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Bir grubun (koşul×ajan) tohumları üzerinden (n_seeds, n_points) eğri matrisi ve x ekseni.

    Tohumların ufku farklıysa (E5: her tohumun alt grafında farklı sayıda ego gelişlerden çıkar) eğriler en kısa
    olanın uzunluğuna kırpılır; x ekseni o tohumdan alınır.
    """
    curves = [np.asarray(a, dtype=float) for a in group[column]]
    shortest = int(np.argmin([c.size for c in curves]))
    n = curves[shortest].size
    matrix = np.vstack([c[:n] for c in curves])
    idx_col = f"{column}__idx"
    x = np.asarray(group[idx_col].iloc[shortest], dtype=float)[:n] + 1 if idx_col in group else np.arange(1, n + 1)
    return matrix, x
