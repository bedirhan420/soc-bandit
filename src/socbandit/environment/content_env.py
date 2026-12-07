"""İçerik önerisi ortamı: her turda bir kullanıcıya k içerik önerilir (slate, öğe-bazlı geri bildirim)."""
from __future__ import annotations

import numpy as np

from socbandit.content.catalog import ContentCatalog
from socbandit.core.interfaces import ClickModel, RecEnvironment
from socbandit.core.types import IntArray, Observation, StepInfo
from socbandit.environment.noise import NoiseTape
from socbandit.environment.state import ObservedStateStore
from socbandit.users.population import UserPopulation


class ContentRecEnvironment(RecEnvironment):
    def __init__(self, population: UserPopulation, catalog: ContentCatalog, click_model: ClickModel,
                 noise: NoiseTape, arrivals: IntArray, slate_size: int) -> None:
        if slate_size > catalog.n_items:
            raise ValueError("slate_size katalog boyutunu aşamaz")
        self._pop, self._catalog, self._click = population, catalog, click_model
        self._noise, self._arrivals, self._k = noise, arrivals, slate_size
        self._arm_ids = np.arange(catalog.n_items, dtype=np.int64)
        self._t = 0
        self._state: ObservedStateStore | None = None

    @property
    def slate_size(self) -> int:
        return self._k

    @property
    def horizon(self) -> int:
        return int(self._arrivals.size)

    def reset(self) -> None:
        """t=0; ObservedStateStore'u sıfırdan kur (her ajan çalışması temiz başlar)."""
        self._t = 0
        self._state = ObservedStateStore(self._pop.graph, self._pop.profiles, self._pop.cold_mask)

    def next_observation(self) -> Observation | None:
        if self._state is None:
            raise RuntimeError("Önce reset() çağrılmalı")
        if self._t >= self.horizon:
            return None
        return Observation(self._t, int(self._arrivals[self._t]), self._arm_ids,
                           self._catalog.vectors, self._state)

    def step(self, obs: Observation, slate: IntArray) -> StepInfo:
        if self._state is None or obs.round_idx != self._t:
            raise RuntimeError("step() geçerli turun gözlemiyle çağrılmalı")
        slate = np.asarray(slate, dtype=np.int64)
        if slate.size != self._k or np.unique(slate).size != self._k:
            raise ValueError(f"slate {self._k} FARKLI kol içermeli")
        if slate.min() < 0 or slate.max() >= self._catalog.n_items:
            raise ValueError("slate katalog dışında kol içeriyor")

        truth, u, t = self._pop.truth, obs.user_id, self._t
        vectors = self._catalog.vectors[slate]
        uniforms = self._noise.uniforms(t, slate)
        is_bot = bool(truth.is_bot[u])
        behavior = truth.bot_behavior
        targets = behavior.target_items if behavior is not None else np.empty(0, dtype=np.int64)

        if is_bot:
            if behavior is None:
                raise RuntimeError("Bot kullanıcı için bot_behavior tanımlı değil")
            genuine = self._click.prob(truth.interests[u], self._catalog.vectors)[slate]
            rewards = behavior.react_with(slate, uniforms, genuine)
            expected, optimal = np.zeros(self._k), 0.0
        else:
            p_all = self._click.prob(truth.interests[u], self._catalog.vectors)
            expected = p_all[slate]
            optimal = float(np.sort(p_all)[-self._k:].sum())
            rewards = (uniforms < expected).astype(np.float64)

        interaction_idx = self._state.n_interactions(u)       # kayıttan ÖNCE
        self._state.record(u, vectors, rewards)               # bot dahil: kirlenme yolu
        self._t += 1
        return StepInfo(
            round_idx=t, user_id=u, is_bot=is_bot, is_cold_user=bool(self._pop.cold_mask[u]),
            user_interaction_idx=interaction_idx, slate=slate, slate_vectors=vectors,
            rewards=rewards, expected_rewards=expected, optimal_expected=optimal,
            target_hits=int(np.isin(slate, targets).sum()),
        )

    def summary(self) -> dict[str, float]:
        return {
            **self._pop.meta,
            "n_bots": float(self._pop.truth.is_bot.sum()),
            "n_cold": float(self._pop.cold_mask.sum()),
            "n_items": float(self._catalog.n_items),
        }

    def bot_mask(self):
        """YALNIZCA analiz için (ör. NELA tespit isabeti): gerçek bot etiketleri. Ajanlara ASLA verilmez."""
        return self._pop.truth.is_bot.copy()

    def oracle_slate(self, user_id: int) -> IntArray:
        """YALNIZCA test/analiz için: gerçek p'ye göre en iyi k içerik. Ajanlara ASLA verilmez."""
        p_all = self._click.prob(self._pop.truth.interests[user_id], self._catalog.vectors)
        return np.argsort(-p_all, kind="stable")[: self._k].astype(np.int64)
