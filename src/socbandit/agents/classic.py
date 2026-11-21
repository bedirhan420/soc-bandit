"""Klasik (bağlamsız) haydutlar: ε-greedy, UCB1, Thompson Sampling (Beta–Bernoulli)."""
from __future__ import annotations

from socbandit.agents.baselines import ArmStatisticsAgent
from socbandit.core.registries import AGENTS
from socbandit.core.types import FloatArray, IntArray, Observation


@AGENTS.register("epsilon_greedy")
class EpsilonGreedyAgent(ArmStatisticsAgent):
    """Her slot için olasılık ε ile rastgele kol, aksi halde en yüksek ampirik CTR (Auer 2002)."""

    name = "epsilon_greedy"

    def __init__(self, epsilon: float = 0.1) -> None:
        super().__init__()
        self.epsilon = epsilon

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        raise NotImplementedError  # TODO(Hafta 3): ampirik ortalama (pulls=0 için iyimser başlangıç)

    def select(self, obs: Observation, k: int) -> IntArray:
        raise NotImplementedError  # TODO(Hafta 3): slot bazında ε-karışımı; slate'te tekrar olmamalı


@AGENTS.register("ucb1")
class UCB1Agent(ArmStatisticsAgent):
    """index = μ̂_a + c·sqrt(2 ln t / n_a); n_a=0 ise +∞ (Auer et al. 2002)."""

    name = "ucb1"

    def __init__(self, c: float = 1.0) -> None:
        super().__init__()
        self.c = c

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        raise NotImplementedError  # TODO(Hafta 3)


@AGENTS.register("thompson")
class ThompsonBetaAgent(ArmStatisticsAgent):
    """θ_a ~ Beta(α0 + başarı, β0 + başarısızlık); top-k θ (Chapelle & Li 2011)."""

    name = "thompson"

    def __init__(self, alpha0: float = 1.0, beta0: float = 1.0) -> None:
        super().__init__()
        self.alpha0, self.beta0 = alpha0, beta0

    def _scores(self, arm_ids: IntArray) -> FloatArray:
        raise NotImplementedError  # TODO(Hafta 3): self._rng.beta(...)
