"""Gözlenebilir durum deposu: ajanlara salt-okunur, ortama yazılabilir (ISP)."""
from __future__ import annotations

import networkx as nx
import numpy as np

from socbandit.core.interfaces import ObservableState
from socbandit.core.types import BoolArray, FloatArray, IntArray


def _readonly(row: FloatArray) -> FloatArray:
    """Satırın salt-okunur görünümü: ajan gözlenebilir durumu yerinde değiştiremez."""
    view: FloatArray = np.asarray(row, dtype=np.float64).view()
    view.flags.writeable = False
    return view


class ObservedStateStore(ObservableState):
    """Profil + gözlenen tıklama histogramı + graf komşulukları.

    Not: histogram GÖZLENEN tıklamalardan beslenir; botların tıklamaları da (kirletici)
    buraya yazılır — bot→komşu bağlam kirlenmesi mekanizması (AS3) tam olarak budur.
    """

    def __init__(self, graph: nx.Graph, profiles: FloatArray, cold_mask: BoolArray) -> None:
        n, d = profiles.shape
        self._graph = graph
        self._neighbors: list[IntArray] = [
            np.fromiter(graph.neighbors(u), dtype=np.int64) for u in range(n)
        ]
        self._profiles = profiles
        self._cold = cold_mask
        self._history = np.zeros((n, d))
        self._history_sq = np.zeros(n)                    # Σ ödül·||v||² (gözlem başına yayılım için)
        self._counts = np.zeros(n, dtype=np.int64)

    # ---- ObservableState (okuma) ----
    @property
    def n_topics(self) -> int:
        return int(self._profiles.shape[1])

    @property
    def n_users(self) -> int:
        return int(self._profiles.shape[0])

    def profile(self, user_id: int) -> FloatArray:
        return _readonly(self._profiles[user_id])

    def history(self, user_id: int) -> FloatArray:
        return _readonly(self._history[user_id])

    def history_sq(self, user_id: int) -> float:
        return float(self._history_sq[user_id])

    def n_interactions(self, user_id: int) -> int:
        return int(self._counts[user_id])

    def neighbors(self, user_id: int) -> IntArray:
        return self._neighbors[user_id]

    def degree(self, user_id: int) -> int:
        return int(self._neighbors[user_id].size)

    # ---- yazma (yalnız ortam) ----
    def record(self, user_id: int, slate_vectors: FloatArray, rewards: FloatArray) -> None:
        """Tıklanan içeriklerin konu vektörlerini kullanıcının histogramına ekler."""
        self._history[user_id] += rewards @ slate_vectors
        self._history_sq[user_id] += float(rewards @ np.einsum("ij,ij->i", slate_vectors, slate_vectors))
        self._counts[user_id] += 1
