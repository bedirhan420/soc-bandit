"""Gözlemci (Observer) metrikleri: her tur StepInfo alır, sonunda sonuç üretir."""
from __future__ import annotations

from typing import Any

import numpy as np

from socbandit.core.interfaces import Metric
from socbandit.core.registries import METRICS
from socbandit.core.types import FloatArray, StepInfo
from socbandit.metrics.functional import intra_list_diversity, one_minus_gini, shannon_entropy


class _PerRoundMetric(Metric):
    """Ortak iskelet: tur başına bir değer biriktirir."""

    def __init__(self) -> None:
        self._values: FloatArray = np.zeros(0)

    def reset(self, horizon: int) -> None:
        self._values = np.zeros(horizon)


@METRICS.register("cumulative_reward")
class CumulativeReward(_PerRoundMetric):
    name = "cumulative_reward"

    def on_step(self, info: StepInfo) -> None:
        self._values[info.round_idx] = 0.0 if info.is_bot else float(info.rewards.sum())

    def result(self) -> dict[str, Any]:
        return {"cum_reward": np.cumsum(self._values)}   # yalnız GERÇEK kullanıcı tıklamaları


@METRICS.register("cumulative_regret")
class CumulativeRegret(_PerRoundMetric):
    """Gerçek kullanıcı turlarının pseudo-regret toplamı + gerçek tur sayısı.

    Bot turları regret'e girmez; bu yüzden FARKLI bot oranlı koşullarda kümülatif regret doğrudan
    karşılaştırılamaz (gerçek tur azaldıkça kendiliğinden küçülür). `genuine_rounds` ile tur başı oran alınır.
    """

    name = "cumulative_regret"

    def __init__(self) -> None:
        super().__init__()
        self._genuine = 0

    def reset(self, horizon: int) -> None:
        super().reset(horizon)
        self._genuine = 0

    def on_step(self, info: StepInfo) -> None:
        self._values[info.round_idx] = info.pseudo_regret
        self._genuine += 0 if info.is_bot else 1

    def result(self) -> dict[str, Any]:
        return {"cum_regret": np.cumsum(self._values), "genuine_rounds": float(self._genuine)}


@METRICS.register("ctr")
class WindowedCTR(Metric):
    """Gerçek kullanıcılar için pencereli eğri, genel CTR ve son %10 CTR'ı."""

    name = "ctr"

    def __init__(self, window: int = 1000) -> None:
        self.window = window
        self._clicks: FloatArray = np.zeros(0)
        self._shown: FloatArray = np.zeros(0)

    def reset(self, horizon: int) -> None:
        self._clicks, self._shown = np.zeros(horizon), np.zeros(horizon)

    def on_step(self, info: StepInfo) -> None:
        if not info.is_bot:
            self._clicks[info.round_idx] = info.rewards.sum()
            self._shown[info.round_idx] = info.rewards.size

    def result(self) -> dict[str, Any]:
        n, w = self._clicks.size, self.window
        c, s = np.cumsum(self._clicks), np.cumsum(self._shown)
        lag = np.zeros(min(w, n))
        c_win = c - np.concatenate([lag, c[: max(n - w, 0)]])
        s_win = s - np.concatenate([lag, s[: max(n - w, 0)]])
        curve = np.divide(c_win, s_win, out=np.full(n, np.nan), where=s_win > 0)
        tail = max(1, n // 10)
        tail_shown = self._shown[-tail:].sum()
        return {
            "ctr_curve": curve,
            "ctr_overall": float(c[-1] / s[-1]) if s[-1] > 0 else float("nan"),
            "ctr_final": float(self._clicks[-tail:].sum() / tail_shown) if tail_shown > 0 else float("nan"),
        }


@METRICS.register("exposure_diversity")
class ExposureDiversity(Metric):
    """1 − Gini (içerik maruziyet dağılımı), ILD ve maruziyet entropisi — yalnız gerçek kullanıcılar."""

    name = "exposure_diversity"

    def __init__(self, n_items: int = 50) -> None:
        self.n_items = n_items
        self._exposure: FloatArray = np.zeros(n_items)
        self._ild_sum, self._n = 0.0, 0

    def reset(self, horizon: int) -> None:
        self._exposure = np.zeros(self.n_items)
        self._ild_sum, self._n = 0.0, 0

    def on_step(self, info: StepInfo) -> None:
        if info.is_bot:
            return
        self._exposure[info.slate] += 1
        self._ild_sum += intra_list_diversity(info.slate_vectors)
        self._n += 1

    def result(self) -> dict[str, Any]:
        return {
            "exposure_counts": self._exposure.copy(),
            "one_minus_gini": one_minus_gini(self._exposure),
            "exposure_entropy": shannon_entropy(self._exposure),
            "ild_mean": self._ild_sum / self._n if self._n else float("nan"),
        }


@METRICS.register("cold_start_curve")
class ColdStartCurve(Metric):
    """k. etkileşimdeki ortalama CTR: soğuk ve sıcak kullanıcılar için ayrı eğri + soğuk eğri AUC'si."""

    name = "cold_start_curve"

    def __init__(self, max_interactions: int = 20) -> None:
        self.max_interactions = max_interactions
        self._clicks: FloatArray = np.zeros((2, max_interactions))   # satır 0 = soğuk, 1 = sıcak
        self._shown: FloatArray = np.zeros((2, max_interactions))

    def reset(self, horizon: int) -> None:
        self._clicks = np.zeros((2, self.max_interactions))
        self._shown = np.zeros((2, self.max_interactions))

    def on_step(self, info: StepInfo) -> None:
        k = info.user_interaction_idx
        if info.is_bot or k >= self.max_interactions:
            return
        row = 0 if info.is_cold_user else 1
        self._clicks[row, k] += info.rewards.sum()
        self._shown[row, k] += info.rewards.size

    def result(self) -> dict[str, Any]:
        curves = np.divide(self._clicks, self._shown, out=np.full(self._clicks.shape, np.nan),
                           where=self._shown > 0)
        cold_valid = curves[0][np.isfinite(curves[0])]
        return {
            "cold_ctr_curve": curves[0],
            "warm_ctr_curve": curves[1],
            "cold_auc": float(cold_valid.mean()) if cold_valid.size else float("nan"),
        }


@METRICS.register("target_exposure")
class TargetExposure(Metric):
    """Hedefli saldırıda: gerçek kullanıcılara gösterilen slate'lerde hedef içeriğin payı."""

    name = "target_exposure"

    def __init__(self) -> None:
        self._hits, self._shown = 0.0, 0.0

    def reset(self, horizon: int) -> None:
        self._hits, self._shown = 0.0, 0.0

    def on_step(self, info: StepInfo) -> None:
        if not info.is_bot:
            self._hits += info.target_hits
            self._shown += info.slate.size

    def result(self) -> dict[str, Any]:
        return {"target_exposure": self._hits / self._shown if self._shown > 0 else 0.0}
