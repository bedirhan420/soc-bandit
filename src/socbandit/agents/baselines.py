"""Taban çizgiler + bağlamsız ajanlar için Template Method tabanı."""
from __future__ import annotations

from abc import abstractmethod

import numpy as np

from socbandit.agents.utils import top_k_indices
from socbandit.core.interfaces import BanditAgent
from socbandit.core.registries import AGENTS
from socbandit.core.types import FloatArray, IntArray, Observation


class ArmStatisticsAgent(BanditAgent):
    """Kol başına küresel (kullanıcıdan bağımsız) sayaçlar; alt sınıflar yalnızca `_scores` yazar.

    Template Method: select() = skorla -> top-k; update() = sayaç güncelle.
    """

    def __init__(self) -> None:
        self._rng: np.random.Generator = np.random.default_rng(0)
        self.pulls: FloatArray = np.zeros(0)
        self.successes: FloatArray = np.zeros(0)
        self.t = 0

    def reset(self, rng: np.random.Generator) -> None:
        self._rng, self.pulls, self.successes, self.t = rng, np.zeros(0), np.zeros(0), 0

    def _ensure_capacity(self, n_arms: int) -> None:
        if self.pulls.size < n_arms:
            pad = n_arms - self.pulls.size
            self.pulls = np.concatenate([self.pulls, np.zeros(pad)])
            self.successes = np.concatenate([self.successes, np.zeros(pad)])

    @abstractmethod
    def _scores(self, arm_ids: IntArray) -> FloatArray:
        """Her aday kol için indeks/skor."""

    def select(self, obs: Observation, k: int) -> IntArray:
        self._ensure_capacity(int(obs.arm_ids.max()) + 1)
        idx = top_k_indices(self._scores(obs.arm_ids), k, self._rng)
        return obs.arm_ids[idx]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        self._ensure_capacity(int(slate.max()) + 1)
        self.pulls[slate] += 1
        self.successes[slate] += rewards
        self.t += 1


@AGENTS.register("random")
class RandomAgent(BanditAgent):
    name = "random"

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def select(self, obs: Observation, k: int) -> IntArray:
        return self._rng.choice(obs.arm_ids, size=k, replace=False).astype(np.int64)

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        return None


@AGENTS.register("popularity")
class PopularityAgent(ArmStatisticsAgent):
    """En çok toplam tıklama alan içerikler (keşif yok; hedefli bot saldırısına açık)."""

    name = "popularity"

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        return self.successes[arm_ids]


@AGENTS.register("common_neighbors")
class CommonNeighborsAgent(BanditAgent):
    """Arkadaş izi sezgisel taban çizgisi: en çok ortak komşusu olan k aday (öğrenmez; klasik bağlantı tahmini).

    Kol özelliklerinde ortak komşu sütunu sondan ikincidir (friend_env.py); eşitlikler rastgele kırılır.
    """

    name = "common_neighbors"

    def __init__(self, column: int = -2) -> None:
        self.column = column
        self._rng = np.random.default_rng(0)

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def select(self, obs: Observation, k: int) -> IntArray:
        return obs.arm_ids[top_k_indices(obs.arm_vectors[:, self.column], k, self._rng)]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        return None
