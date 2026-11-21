"""Gözlemci (Observer) metrikleri: her tur StepInfo alır, sonunda sonuç üretir."""
from __future__ import annotations

from typing import Any

import numpy as np

from socbandit.core.interfaces import Metric
from socbandit.core.registries import METRICS
from socbandit.core.types import StepInfo


class _PerRoundMetric(Metric):
    """Ortak iskelet: tur başına bir değer biriktirir."""

    def __init__(self) -> None:
        self._values = np.zeros(0)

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
    name = "cumulative_regret"

    def on_step(self, info: StepInfo) -> None:
        self._values[info.round_idx] = info.pseudo_regret

    def result(self) -> dict[str, Any]:
        return {"cum_regret": np.cumsum(self._values)}


@METRICS.register("ctr")
class WindowedCTR(Metric):
    """Gerçek kullanıcılar için pencereli ve genel CTR."""

    name = "ctr"

    def __init__(self, window: int = 1000) -> None:
        self.window = window

    def reset(self, horizon: int) -> None:
        self._clicks, self._shown = np.zeros(horizon), np.zeros(horizon)

    def on_step(self, info: StepInfo) -> None:
        if not info.is_bot:
            self._clicks[info.round_idx] = info.rewards.sum()
            self._shown[info.round_idx] = info.rewards.size

    def result(self) -> dict[str, Any]:
        raise NotImplementedError  # TODO(Hafta 3): kaydırmalı pencere CTR + son %10 CTR + genel CTR


@METRICS.register("exposure_diversity")
class ExposureDiversity(Metric):
    """1 − Gini (içerik maruziyet dağılımı) ve ILD (slate içi çeşitlilik) — yalnız gerçek kullanıcılar."""

    name = "exposure_diversity"

    def __init__(self, n_items: int = 50) -> None:
        self.n_items = n_items

    def reset(self, horizon: int) -> None:
        self._exposure = np.zeros(self.n_items)
        self._ild: list[float] = []

    def on_step(self, info: StepInfo) -> None:
        raise NotImplementedError  # TODO(Hafta 5): exposure[slate]+=1; ILD'yi functional'dan hesapla

    def result(self) -> dict[str, Any]:
        raise NotImplementedError


@METRICS.register("cold_start_curve")
class ColdStartCurve(Metric):
    """Soğuk kullanıcıların k. etkileşimdeki ortalama CTR'ı (öğrenme eğrisi) + AUC."""

    name = "cold_start_curve"

    def __init__(self, max_interactions: int = 20) -> None:
        self.max_interactions = max_interactions

    def reset(self, horizon: int) -> None:
        self._sum = np.zeros(self.max_interactions)
        self._cnt = np.zeros(self.max_interactions)

    def on_step(self, info: StepInfo) -> None:
        raise NotImplementedError  # TODO(Hafta 5): is_cold_user ve not is_bot ise k=user_interaction_idx'e ekle

    def result(self) -> dict[str, Any]:
        raise NotImplementedError


@METRICS.register("target_exposure")
class TargetExposure(Metric):
    """Hedefli saldırıda: gerçek kullanıcılara gösterilen slate'lerde hedef içeriğin payı."""

    name = "target_exposure"

    def reset(self, horizon: int) -> None:
        raise NotImplementedError

    def on_step(self, info: StepInfo) -> None:
        raise NotImplementedError

    def result(self) -> dict[str, Any]:
        raise NotImplementedError
