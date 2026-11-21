"""Graf düzgünleştirme stratejileri: komşu ortalaması, Laplacian, yayılım."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import GraphSmoother, ObservableState
from socbandit.core.registries import SMOOTHERS
from socbandit.core.types import FloatArray


def _normalized(h: FloatArray) -> FloatArray:
    s = h.sum()
    return h / s if s > 0 else np.full_like(h, 1.0 / h.size)


@SMOOTHERS.register("identity")
class IdentitySmoother(GraphSmoother):
    """Null Object: komşu bilgisi kullanma (ablasyonda 'ağ yok' koşulu)."""

    def smooth(self, user_id: int, state: ObservableState) -> FloatArray:
        return _normalized(state.history(user_id))


@SMOOTHERS.register("neighbor_mean")
class NeighborMeanSmoother(GraphSmoother):
    """z_N(u) = ortalama_{v∈N(u), tıklaması var} normalize(h_v).

    Her komşu bir oy sayılır (tıklama sayısıyla ağırlıklanmaz): çok tıklayan bot tek başına baskın
    olmaz. Tıklaması olan komşu yoksa düzgün dağılım döner (bilgi yok).
    """

    def smooth(self, user_id: int, state: ObservableState) -> FloatArray:
        total = np.zeros(state.n_topics)
        voters = 0
        for neighbor in state.neighbors(user_id):
            history = state.history(int(neighbor))
            clicks = float(history.sum())
            if clicks > 0.0:
                total += history / clicks
                voters += 1
        return total / voters if voters else np.full(state.n_topics, 1.0 / state.n_topics)


@SMOOTHERS.register("laplacian")
class LaplacianSmoother(GraphSmoother):
    """Graf Laplacian düzgünleştirme: Z* = (I + γ L_sym)^{-1} Z  (Gang of Bandits / SemiGraphTS esinli).

    Global işlem: Z matrisini her `refresh_every` turda bir yeniden hesapla ve önbellekle.
    """

    def __init__(self, gamma: float = 1.0, refresh_every: int = 500) -> None:
        self.gamma, self.refresh_every = gamma, refresh_every

    def smooth(self, user_id: int, state: ObservableState) -> FloatArray:
        raise NotImplementedError  # TODO(Hafta 4, isteğe bağlı): seyrek çözücü (scipy.sparse.linalg.spsolve)


@SMOOTHERS.register("propagation")
class PropagationSmoother(GraphSmoother):
    """k-adım yayılım: Z^{(j+1)} = (1-α)·Â·Z^{(j)} + α·Z^{(0)}  (APPNP benzeri)."""

    def __init__(self, alpha: float = 0.2, hops: int = 2) -> None:
        self.alpha, self.hops = alpha, hops

    def smooth(self, user_id: int, state: ObservableState) -> FloatArray:
        raise NotImplementedError  # TODO(Hafta 4, isteğe bağlı): hops-sıçramalı komşu ortalaması
