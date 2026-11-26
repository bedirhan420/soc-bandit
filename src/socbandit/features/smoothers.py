"""Graf düzgünleştirme stratejileri: komşu ortalaması, Laplacian, yayılım."""
from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from socbandit.core.interfaces import GraphSmoother, ObservableState
from socbandit.core.registries import SMOOTHERS
from socbandit.core.types import BoolArray, FloatArray, IntArray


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


class _GlobalSmoother(GraphSmoother):
    """Tüm kullanıcıların düzgünleştirilmiş matrisini önbellekleyen ortak taban (Template Method).

    Alt sınıf yalnız `_compute(Z0, has_clicks, adjacency)` yazar. Matris her `refresh_every`
    çağrıda bir (ya da durum nesnesi değişince) yeniden hesaplanır; aradaki çağrılar önbellekten
    okunur. Ajan her koşuda yeniden kurulduğu için önbellek koşular arasında sızmaz.
    """

    def __init__(self, refresh_every: int) -> None:
        if refresh_every < 1:
            raise ValueError("refresh_every >= 1 olmalı")
        self.refresh_every = refresh_every
        self._state_ref: ObservableState | None = None
        self._adjacency: sp.csr_matrix | None = None
        self._cache: FloatArray | None = None
        self._calls_since_refresh = 0

    def smooth(self, user_id: int, state: ObservableState) -> FloatArray:
        if state is not self._state_ref:
            self._state_ref, self._adjacency, self._cache = state, _adjacency(state), None
        if self._cache is None or self._calls_since_refresh >= self.refresh_every:
            z0, has_clicks = _history_matrix(state)
            assert self._adjacency is not None
            self._cache = self._compute(z0, has_clicks, self._adjacency)
            self._calls_since_refresh = 0
        self._calls_since_refresh += 1
        return np.array(self._cache[user_id], dtype=np.float64)

    def _compute(self, z0: FloatArray, has_clicks: BoolArray, adjacency: sp.csr_matrix) -> FloatArray:
        raise NotImplementedError


def _adjacency(state: ObservableState) -> sp.csr_matrix:
    n = state.n_users
    rows, cols = [], []
    for u in range(n):
        nb = state.neighbors(u)
        rows.append(np.full(nb.size, u, dtype=np.int64))
        cols.append(np.asarray(nb, dtype=np.int64))
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    return sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))


def _history_matrix(state: ObservableState) -> tuple[FloatArray, BoolArray]:
    """Z0: satırları normalize tıklama histogramı; tıklaması olmayan kullanıcıda düzgün dağılım."""
    n, d = state.n_users, state.n_topics
    z0 = np.full((n, d), 1.0 / d)
    has_clicks = np.zeros(n, dtype=bool)
    for u in range(n):
        h = state.history(u)
        total = float(h.sum())
        if total > 0.0:
            z0[u] = h / total
            has_clicks[u] = True
    return z0, has_clicks


@SMOOTHERS.register("laplacian")
class LaplacianSmoother(_GlobalSmoother):
    """Yarı-denetimli Laplacian düzgünleştirme (Gang of Bandits / SemiGraphTS esinli).

    min_Z  Σ_u w_u ||z_u − z0_u||²  +  γ Σ_{(u,v)∈E} ||z_u − z_v||²   ⇒   (W + γL) Z = W Z0

    L = D − A birleşik Laplacian; w_u = 1 (tıklaması var) ya da `unlabeled_weight` (yok). (W + γL)
    bir M-matrisi olduğundan her satır Z0 satırlarının dışbükey birleşimidir: sonuç olasılık
    vektörüdür. NeighborMeanSmoother'dan farkı: kullanıcının kendi geçmişini de içerir ve bilgiyi
    çok adım öteye taşır (2-hop, 3-hop… komşular da etkiler).
    """

    def __init__(self, gamma: float = 1.0, refresh_every: int = 200, unlabeled_weight: float = 1e-3) -> None:
        super().__init__(refresh_every)
        if gamma < 0 or unlabeled_weight <= 0:
            raise ValueError("gamma >= 0 ve unlabeled_weight > 0 olmalı")
        self.gamma, self.unlabeled_weight = gamma, unlabeled_weight

    def _compute(self, z0: FloatArray, has_clicks: BoolArray, adjacency: sp.csr_matrix) -> FloatArray:
        w = np.where(has_clicks, 1.0, self.unlabeled_weight)
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        lap = sp.diags(degree) - adjacency
        system = (sp.diags(w) + self.gamma * lap).tocsc()
        z = spla.spsolve(system, w[:, None] * z0)
        z = np.clip(np.asarray(z).reshape(z0.shape), 0.0, None)
        return z / z.sum(axis=1, keepdims=True)


@SMOOTHERS.register("propagation")
class PropagationSmoother(_GlobalSmoother):
    """k-adım yayılım (APPNP benzeri): Z^{(j+1)} = (1−α)·P·Z^{(j)} + α·Z^{(0)},  P = D^{-1}A.

    `hops` adım sonra kullanıcı, `hops` sıçrama uzaklığa kadar olan komşulardan bilgi alır;
    α kullanıcının kendi geçmişine geri dönme olasılığıdır. Komşusu olmayan düğüm Z0'da kalır.
    """

    def __init__(self, alpha: float = 0.2, hops: int = 2, refresh_every: int = 200) -> None:
        super().__init__(refresh_every)
        if not 0.0 <= alpha <= 1.0 or hops < 1:
            raise ValueError("alpha [0,1] aralığında ve hops >= 1 olmalı")
        self.alpha, self.hops = alpha, hops

    def _compute(self, z0: FloatArray, has_clicks: BoolArray, adjacency: sp.csr_matrix) -> FloatArray:
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        isolated = degree == 0
        inv = np.where(isolated, 0.0, 1.0 / np.where(isolated, 1.0, degree))
        transition = sp.diags(inv) @ adjacency
        z = z0.copy()
        for _ in range(self.hops):
            z = (1.0 - self.alpha) * (transition @ z) + self.alpha * z0
            z[isolated] = z0[isolated]
        return z


@SMOOTHERS.register("shuffled_neighbor_mean")
class ShuffledNeighborMeanSmoother(GraphSmoother):
    """KONTROL: derece-korumalı rastgele yeniden bağlanmış grafta komşu ortalaması.

    Gerçek graf, çift-kenar takasıyla (double edge swap) yeniden bağlanır: her kullanıcının derecesi
    aynı kalır, ama komşular artık rastgeledir (homofili yok olur). Ağ destekli bir ajanın kazancı bu
    kontrolde de sürüyorsa, kazanç sosyal yapıdan değil, başka kullanıcıların tıklamalarındaki
    popülasyon düzeyindeki bilgiden (genel ön bilgi) gelmektedir.
    """

    def __init__(self, seed: int = 0, swaps_per_edge: int = 10) -> None:
        self.seed, self.swaps_per_edge = seed, swaps_per_edge
        self._state_ref: ObservableState | None = None
        self._neighbors: list[IntArray] = []
        self._inner = NeighborMeanSmoother()

    def _rewire(self, state: ObservableState) -> list[IntArray]:
        graph = nx.Graph()
        graph.add_nodes_from(range(state.n_users))
        for u in range(state.n_users):
            graph.add_edges_from((u, int(v)) for v in state.neighbors(u) if u < int(v))
        n_edges = graph.number_of_edges()
        if n_edges >= 2:
            nx.double_edge_swap(graph, nswap=self.swaps_per_edge * n_edges,
                                max_tries=100 * self.swaps_per_edge * n_edges, seed=self.seed)
        return [np.fromiter(graph.neighbors(u), dtype=np.int64) for u in range(state.n_users)]

    def view(self, state: ObservableState) -> ObservableState:
        """Durumun yeniden bağlanmış graf görünümü (HANS gibi kendi komşu hesabını yapanlar için)."""
        if state is not self._state_ref:
            self._state_ref, self._neighbors = state, self._rewire(state)
        return _RewiredView(state, self._neighbors)

    def smooth(self, user_id: int, state: ObservableState) -> FloatArray:
        return self._inner.smooth(user_id, self.view(state))


class _RewiredView(ObservableState):
    """Durumu komşuluk listesi değiştirilmiş hâliyle gösteren salt-okunur sarmalayıcı (Proxy)."""

    def __init__(self, state: ObservableState, neighbors: list[IntArray]) -> None:
        self._state, self._nb = state, neighbors

    @property
    def n_topics(self) -> int:
        return self._state.n_topics

    @property
    def n_users(self) -> int:
        return self._state.n_users

    def profile(self, user_id: int) -> FloatArray:
        return self._state.profile(user_id)

    def history(self, user_id: int) -> FloatArray:
        return self._state.history(user_id)

    def history_sq(self, user_id: int) -> float | None:
        return self._state.history_sq(user_id)

    def n_interactions(self, user_id: int) -> int:
        return self._state.n_interactions(user_id)

    def neighbors(self, user_id: int) -> IntArray:
        return self._nb[user_id]

    def degree(self, user_id: int) -> int:
        return int(self._nb[user_id].size)
