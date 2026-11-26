"""Arkadaş önerisi ortamı (SNAP ego-Facebook izi, E5): kol = aday kullanıcı, ödül = bağlantı kabulü.

Tasarım (sürüm 1, durağan graf):
* Aday kümesi: kullanıcının arkadaşlarının arkadaşları (kendisi, mevcut arkadaşları ve daha önce kabul ettiği
  adaylar hariç); en fazla `max_candidates`, eksikse rastgele arkadaş olmayanlarla tamamlanır. Örnekleme ajandan
  bağımsız, tura bağlı bir tohumdan yapılır (ortak rastgele sayılar).
* Kabul olasılığı: AcceptanceModel(ortak komşu sayısı, gizli ilgi benzerliği [kosinüs]).
* Kol özellikleri (herkese açık): [aday profili (d), log(1+ortak komşu), log(1+derece)/log(n)].
* Kabul edilen adayın PROFİLİ kullanıcının geçmişine yazılır (konu uzayında "kiminle arkadaş oluyor").
* Graf durağandır: kabul edilen bağlantı aday kümesinden çıkar ama komşuluğa eklenmez (dinamik graf, önbellekli
  graf düzgünleştiricileri bayatlatacağı için sürüm 2'ye bırakıldı).
* Pişmanlık: o turun aday kümesindeki en iyi k kabul olasılığına göre (pseudo-regret).
* Aday havuzu kabul edilenlerle tükenirse (küçük graflarda) o tur için hariç tutma kaldırılır (sayılır).
* Arkadaş olmayanı k'den az olan kullanıcılar (BFS alt grafında ego düğümü herkesle arkadaştır) gelişlerden
  çıkarılır; sayıları özetde `n_ineligible_users`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import networkx as nx
import numpy as np

from socbandit.core.interfaces import AcceptanceModel, RecEnvironment
from socbandit.core.types import FloatArray, IntArray, Observation, StepInfo
from socbandit.environment.state import ObservedStateStore
from socbandit.users.population import UserPopulation


class CandidateGenerator(ABC):
    """Aday kümesi stratejisi (Strateji)."""

    @abstractmethod
    def candidates(self, graph: nx.Graph, user_id: int, excluded: set[int], rng: np.random.Generator) -> IntArray:
        ...


class FriendOfFriendCandidates(CandidateGenerator):
    """Komşuların komşuları (kendisi, mevcut komşular ve `excluded` hariç), en fazla `max_candidates`.

    FoF sayısı yetmezse rastgele arkadaş olmayanlarla tamamlanır (her zaman en az `min_candidates`).
    """

    def __init__(self, max_candidates: int = 30, min_candidates: int = 10) -> None:
        if min_candidates > max_candidates:
            raise ValueError("min_candidates ≤ max_candidates olmalı")
        self.max_candidates, self.min_candidates = max_candidates, min_candidates

    def candidates(self, graph: nx.Graph, user_id: int, excluded: set[int], rng: np.random.Generator) -> IntArray:
        friends = set(graph.neighbors(user_id))
        blocked = friends | excluded | {user_id}
        fof = sorted({w for v in friends for w in graph.neighbors(v)} - blocked)
        if len(fof) > self.max_candidates:
            fof = sorted(rng.choice(fof, size=self.max_candidates, replace=False).tolist())
        if len(fof) < self.min_candidates:
            others = np.array(sorted(set(range(graph.number_of_nodes())) - blocked - set(fof)), dtype=np.int64)
            need = min(self.min_candidates - len(fof), others.size)
            if need > 0:
                fof = sorted(fof + rng.choice(others, size=need, replace=False).tolist())
        return np.asarray(fof, dtype=np.int64)


class FriendRecEnvironment(RecEnvironment):
    """Arkadaş önerisi ortamı; ayrıntı modül belgesinde."""

    def __init__(self, population: UserPopulation, acceptance: AcceptanceModel,
                 candidates: CandidateGenerator, slate_size: int, arrivals: IntArray,
                 noise_seed: int, candidate_seed: int) -> None:
        self._pop, self._acc, self._cand = population, acceptance, candidates
        self._noise_seed, self._candidate_seed = noise_seed, candidate_seed
        g = population.graph
        n = g.number_of_nodes()
        # Herkesle zaten arkadaş olan (ör. BFS alt grafındaki ego düğümü) kullanıcıya önerilecek kimse yoktur:
        # arkadaş olmayan sayısı k'den azsa kullanıcı gelişlerden çıkarılır (tüm ajanlar için aynı → CRN korunur).
        non_friends = n - 1 - np.array([g.degree(u) for u in range(n)])
        self._eligible = non_friends >= slate_size
        arrivals = np.asarray(arrivals, dtype=np.int64)
        self._k, self._arrivals = slate_size, arrivals[self._eligible[arrivals]]
        self._degree_feature = np.log1p(np.array([g.degree(u) for u in range(n)], dtype=float)) / np.log(max(n, 2))
        interests = population.truth.interests
        norms = np.linalg.norm(interests, axis=1, keepdims=True)
        self._unit = interests / np.maximum(norms, 1e-12)
        self._adj = nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr", dtype=float)
        self._state: ObservedStateStore | None = None
        self._t = 0
        self._accepted: list[set[int]] = []
        self._current: tuple[int, IntArray, FloatArray, FloatArray] | None = None
        self._exhausted = 0

    @property
    def slate_size(self) -> int:
        return self._k

    @property
    def horizon(self) -> int:
        return int(self._arrivals.size)

    def reset(self) -> None:
        pop = self._pop
        self._state = ObservedStateStore(pop.graph, pop.profiles, pop.cold_mask)
        self._t = 0
        self._accepted = [set() for _ in range(pop.graph.number_of_nodes())]
        self._current = None
        self._exhausted = 0

    def _round_rng(self, base: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([base, self._t]))

    def next_observation(self) -> Observation | None:
        if self._state is None:
            raise RuntimeError("Önce reset() çağrılmalı")
        if self._t >= self.horizon:
            return None
        u = int(self._arrivals[self._t])
        cands = self._cand.candidates(self._pop.graph, u, self._accepted[u], self._round_rng(self._candidate_seed))
        if cands.size < self._k:                    # kabul edilenler havuzu tüketti: yeniden önerilebilsinler
            self._exhausted += 1
            cands = self._cand.candidates(self._pop.graph, u, set(), self._round_rng(self._candidate_seed))
        if cands.size < self._k:
            raise RuntimeError(f"Kullanıcı {u} için yeterli aday yok ({cands.size} < {self._k})")
        common = np.asarray(self._adj[[u]] @ self._adj[:, cands].toarray()).ravel()
        features = np.hstack([self._pop.profiles[cands], np.log1p(common)[:, None],
                              self._degree_feature[cands][:, None]])
        p_accept = self._acc.prob(common.astype(np.int64), self._unit[cands] @ self._unit[u])
        self._current = (u, cands, features, p_accept)
        return Observation(self._t, u, cands, features, self._state)

    def step(self, obs: Observation, slate: IntArray) -> StepInfo:
        if self._state is None or self._current is None or obs.round_idx != self._t:
            raise RuntimeError("step() geçerli turun gözlemiyle çağrılmalı")
        u, cands, features, p_accept = self._current
        slate = np.asarray(slate, dtype=np.int64)
        position = {int(c): i for i, c in enumerate(cands)}
        if slate.size != self._k or np.unique(slate).size != self._k or any(int(a) not in position for a in slate):
            raise ValueError(f"slate bu turun adaylarından {self._k} FARKLI kişi içermeli")
        idx = np.array([position[int(a)] for a in slate])
        uniforms = self._round_rng(self._noise_seed).random(self._pop.graph.number_of_nodes())[slate]
        expected = p_accept[idx]
        rewards = (uniforms < expected).astype(np.float64)
        optimal = float(np.sort(p_accept)[-self._k:].sum())
        d = self._pop.profiles.shape[1]
        interaction_idx = self._state.n_interactions(u)
        self._state.record(u, features[idx, :d], rewards)        # kabul edilenlerin profilleri → geçmiş
        self._accepted[u].update(int(a) for a, r in zip(slate, rewards, strict=True) if r > 0)
        self._t += 1
        self._current = None
        return StepInfo(round_idx=obs.round_idx, user_id=u, is_bot=False,
                        is_cold_user=bool(self._pop.cold_mask[u]), user_interaction_idx=interaction_idx,
                        slate=slate, slate_vectors=features[idx], rewards=rewards,
                        expected_rewards=expected, optimal_expected=optimal)

    def summary(self) -> dict[str, float]:
        return {**self._pop.meta, "n_bots": 0.0, "n_cold": float(self._pop.cold_mask.sum()),
                "n_exhausted_rounds": float(self._exhausted),
                "n_ineligible_users": float((~self._eligible).sum())}
