"""Arkadaş önerisi ortamı (SNAP ego-Facebook izi): kol = aday kullanıcı, ödül = bağlantı kabulü."""
from __future__ import annotations

from abc import ABC, abstractmethod

import networkx as nx
import numpy as np

from socbandit.core.interfaces import AcceptanceModel, RecEnvironment
from socbandit.core.types import IntArray, Observation, StepInfo
from socbandit.users.population import UserPopulation


class CandidateGenerator(ABC):
    """Aday kümesi stratejisi (Strateji)."""

    @abstractmethod
    def candidates(self, graph: nx.Graph, user_id: int, rng: np.random.Generator) -> IntArray: ...


class FriendOfFriendCandidates(CandidateGenerator):
    """Komşuların komşuları (kendisi ve mevcut komşular hariç), en fazla `max_candidates`."""

    def __init__(self, max_candidates: int = 30) -> None:
        self.max_candidates = max_candidates

    def candidates(self, graph: nx.Graph, user_id: int, rng: np.random.Generator) -> IntArray:
        raise NotImplementedError  # TODO(Hafta 5, isteğe bağlı iz)


class FriendRecEnvironment(RecEnvironment):
    """Kabul olasılığı: AcceptanceModel(ortak komşu sayısı, gizli ilgi benzerliği).

    Kabul edilen bağlantı grafa EKLENİR (graf dinamik) -> üçgen kapanması etkisi; ortak komşu
    sayıları her turda yeniden hesaplanır. Ajan özellikleri: [aday profili, ortak komşu, derece].
    """

    def __init__(self, population: UserPopulation, acceptance: AcceptanceModel,
                 candidates: CandidateGenerator, slate_size: int, horizon: int) -> None:
        self._pop, self._acc, self._cand = population, acceptance, candidates
        self._k, self._horizon = slate_size, horizon

    @property
    def slate_size(self) -> int:
        return self._k

    @property
    def horizon(self) -> int:
        return self._horizon

    def reset(self) -> None:
        raise NotImplementedError  # TODO(Hafta 5): grafın kopyasını al (ajanlar arası bağımsızlık!)

    def next_observation(self) -> Observation | None:
        raise NotImplementedError

    def step(self, obs: Observation, slate: IntArray) -> StepInfo:
        raise NotImplementedError
