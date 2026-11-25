"""Kullanıcı temsilleri. NeighborAugmentedRepresentation bir DECORATOR'dır (OCP)."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import GraphSmoother, ObservableState, UserRepresentation
from socbandit.core.registries import REPRESENTATIONS
from socbandit.core.types import FloatArray


@REPRESENTATIONS.register("self")
class SelfRepresentation(UserRepresentation):
    """z_self = (1-μ)·profil + μ·normalize(kendi tıklama geçmişi),  μ = tıklama / (tıklama + history_prior).

    Kanıt ölçüsü TIKLAMA sayısıdır (gösterim değil): tıklama yokken profil kalır. Soğuk kullanıcıda
    profil düzgün dağılımdır → komşu bilgisinin değer katacağı yer burasıdır.
    """

    def __init__(self, history_prior: float = 5.0) -> None:
        self.history_prior = history_prior

    def dim(self, n_topics: int) -> int:
        return n_topics

    def represent(self, user_id: int, state: ObservableState) -> FloatArray:
        history = state.history(user_id)
        clicks = float(history.sum())
        if clicks <= 0.0:
            return np.asarray(state.profile(user_id), dtype=np.float64)
        mu = clicks / (clicks + self.history_prior)
        return np.asarray((1.0 - mu) * state.profile(user_id) + mu * history / clicks, dtype=np.float64)


@REPRESENTATIONS.register("neighbor_augmented")
class NeighborAugmentedRepresentation(UserRepresentation):
    """z = (1-λ)·z_inner + λ·smoother(u). λ = neighbor_weight (ablasyon parametresi)."""

    def __init__(self, inner: UserRepresentation, smoother: GraphSmoother, neighbor_weight: float) -> None:
        if not 0.0 <= neighbor_weight <= 1.0:
            raise ValueError("neighbor_weight [0,1] aralığında olmalı")
        self.inner, self.smoother, self.neighbor_weight = inner, smoother, neighbor_weight

    def dim(self, n_topics: int) -> int:
        return self.inner.dim(n_topics)

    def represent(self, user_id: int, state: ObservableState) -> FloatArray:
        lam = self.neighbor_weight
        z_inner = self.inner.represent(user_id, state)
        z_graph = self.smoother.smooth(user_id, state)
        return np.asarray((1.0 - lam) * z_inner + lam * z_graph, dtype=np.float64)


@REPRESENTATIONS.register("neighbor_block")
class NeighborBlockRepresentation(UserRepresentation):
    """z = [z_inner ; smoother(u)]: kullanıcı ve komşu bilgisi AYRI bloklar (DECORATOR).

    Sabit λ ile karıştırmak yerine iki bloğun ağırlığını LinUCB'nin ridge regresyonu öğrenir.
    Ağırlık tüm kullanıcılar için ortaktır (θ paylaşımlı); kullanıcı başına uyarlama HANS'ın işidir.
    Bu, sabit ağırlıklı karışıma karşı "ağırlığı veriden öğren" temel karşılaştırmasıdır.
    """

    def __init__(self, inner: UserRepresentation, smoother: GraphSmoother) -> None:
        self.inner, self.smoother = inner, smoother

    def dim(self, n_topics: int) -> int:
        return 2 * self.inner.dim(n_topics)

    def represent(self, user_id: int, state: ObservableState) -> FloatArray:
        z_inner = self.inner.represent(user_id, state)
        z_graph = self.smoother.smooth(user_id, state)
        return np.asarray(np.concatenate([z_inner, z_graph]), dtype=np.float64)
