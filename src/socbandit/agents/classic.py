"""Klasik (bağlamsız) haydutlar: ε-greedy, UCB1, Thompson Sampling (Beta–Bernoulli)."""
from __future__ import annotations

import numpy as np

from socbandit.agents.baselines import ArmStatisticsAgent
from socbandit.agents.utils import top_k_indices
from socbandit.core.registries import AGENTS
from socbandit.core.types import FloatArray, IntArray, Observation


@AGENTS.register("epsilon_greedy")
class EpsilonGreedyAgent(ArmStatisticsAgent):
    """Her slot için olasılık ε ile rastgele kol, aksi halde en yüksek ampirik CTR (Auer 2002).

    Hiç çekilmemiş kollar `optimistic_init` değeriyle başlar (her kol en az bir kez denenir).
    """

    name = "epsilon_greedy"

    def __init__(self, epsilon: float = 0.1, optimistic_init: float = 1.0) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon [0,1] aralığında olmalı")
        super().__init__()
        self.epsilon, self.optimistic_init = epsilon, optimistic_init

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        pulls = self.pulls[arm_ids]
        init = np.full(pulls.shape, self.optimistic_init)
        return np.asarray(np.divide(self.successes[arm_ids], pulls, out=init, where=pulls > 0), dtype=np.float64)

    def select(self, obs: Observation, k: int) -> IntArray:
        arms = obs.arm_ids
        self._ensure_capacity(int(arms.max()) + 1)
        ranking = arms[top_k_indices(self._scores(arms), arms.size, self._rng)]  # eşitlikler rastgele kırılır
        taken: set[int] = set()
        chosen: list[int] = []
        for _ in range(k):
            if self._rng.random() < self.epsilon:
                pool = [int(a) for a in arms if int(a) not in taken]
                pick = int(self._rng.choice(pool))
            else:
                pick = next(int(a) for a in ranking if int(a) not in taken)
            taken.add(pick)
            chosen.append(pick)
        return np.asarray(chosen, dtype=np.int64)


@AGENTS.register("ucb1")
class UCB1Agent(ArmStatisticsAgent):
    """index = μ̂_a + c·sqrt(2 ln N / n_a); n_a=0 ise +∞ (Auer et al. 2002).

    N = toplam kol çekim sayısı (slate'te her öğe bir çekimdir).
    """

    name = "ucb1"

    def __init__(self, c: float = 1.0) -> None:
        super().__init__()
        self.c = c

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        pulls = self.pulls[arm_ids]
        total = max(float(self.pulls.sum()), 2.0)
        mean = np.divide(self.successes[arm_ids], pulls, out=np.zeros(pulls.shape), where=pulls > 0)
        scores = np.asarray(mean + self.c * np.sqrt(2.0 * np.log(total) / np.maximum(pulls, 1.0)), dtype=np.float64)
        scores[pulls == 0] = np.inf
        return scores


@AGENTS.register("thompson")
class ThompsonBetaAgent(ArmStatisticsAgent):
    """θ_a ~ Beta(α0 + başarı, β0 + başarısızlık); en büyük k θ seçilir (Chapelle & Li 2011)."""

    name = "thompson"

    def __init__(self, alpha0: float = 1.0, beta0: float = 1.0) -> None:
        super().__init__()
        self.alpha0, self.beta0 = alpha0, beta0

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        successes, pulls = self.successes[arm_ids], self.pulls[arm_ids]
        return np.asarray(self._rng.beta(self.alpha0 + successes, self.beta0 + pulls - successes), dtype=np.float64)
