"""Kullanıcı temsilleri. NeighborAugmentedRepresentation bir DECORATOR'dır (OCP)."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import GraphSmoother, ObservableState, UserRepresentation
from socbandit.core.registries import REPRESENTATIONS
from socbandit.core.types import FloatArray


@REPRESENTATIONS.register("self")
class SelfRepresentation(UserRepresentation):
    """z_self = (1-μ)·profil + μ·normalize(kendi tıklama geçmişi); μ geçmiş arttıkça büyür.

    Soğuk kullanıcıda geçmiş boş → profil (boş/düzgün) baskın: komşu bilgisinin değer katacağı yer.
    """

    def __init__(self, history_prior: float = 5.0) -> None:
        self.history_prior = history_prior

    def dim(self, n_topics: int) -> int:
        return n_topics

    def represent(self, user_id: int, state: ObservableState) -> FloatArray:
        # TODO(Hafta 3): n = state.n_interactions(u); μ = n/(n+history_prior); karışımı döndür
        raise NotImplementedError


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
