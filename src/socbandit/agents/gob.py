"""GOB.Lin (Cesa-Bianchi, Gentile ve Zappella, 2013, "A Gang of Bandits").

Her kullanıcının KENDİ doğrusal modeli θ_i vardır (içerik konu vektörü + sabit terim üzerinde). Modeller sosyal graf
üzerinden birbirine bağlanır: düzenlileştirici Σ_i ||θ_i||² + Σ_(i,j)∈E ||θ_i − θ_j||², yani (I + L) ⊗ I_d.
Bu, makaledeki dönüştürülmüş bağlam φ = (A^{-1/2} ⊗ I)(e_i ⊗ x) ile aynı tahmini verir; burada düzenlileştirici
doğrudan ridge matrisine konur ve M⁻¹ Sherman–Morrison ile güncellenir (O((n·d)²) bellek ve güncelleme).
Bu yüzden yalnızca KÜÇÜK ağlar için uygundur (öneri formunda da böyle planlandı).

`use_graph=False` → A = I: bağımsız kullanıcı başına LinUCB (makaledeki LinUCB-IND karşılaştırması).
Ajan profil, tıklama geçmişi ya da komşu tıklamalarını KULLANMAZ; graf yalnızca düzenlileştiricide yer alır.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from socbandit.core.interfaces import BanditAgent
from socbandit.core.types import FloatArray, IntArray, Observation
from socbandit.agents.utils import top_k_indices

_MAX_DIM = 6000   # n·d bunu aşarsa (≈ 290 MB yoğun matris) reddet


class GOBLinAgent(BanditAgent):
    name = "gob_lin"

    def __init__(self, alpha: float = 1.0, use_graph: bool = True, coupling: float = 1.0) -> None:
        if alpha < 0 or coupling < 0:
            raise ValueError("alpha ve coupling ≥ 0 olmalı")
        self.alpha, self.use_graph, self.coupling = alpha, use_graph, coupling
        self._rng = np.random.default_rng(0)
        self._m_inv: FloatArray | None = None
        self._b: FloatArray | None = None
        self._d = 0
        self._pending: tuple[int, FloatArray] | None = None

    def reset(self, rng: np.random.Generator) -> None:
        self._rng, self._m_inv, self._b, self._pending = rng, None, None, None

    @staticmethod
    def _features(obs: Observation) -> FloatArray:
        v = np.asarray(obs.arm_vectors, dtype=np.float64)
        return np.hstack([v, np.ones((v.shape[0], 1))])

    def _init(self, obs: Observation, d: int) -> None:
        n = obs.state.n_users
        if not self.use_graph:                      # blok-köşegen: kullanıcı başına d×d, her boyutta ölçeklenir
            self._blocks = np.tile(np.eye(d), (n, 1, 1))
            self._m_inv = np.zeros((0, 0))
            self._b = np.zeros(n * d)
            self._d = d
            return
        if n * d > _MAX_DIM:
            raise ValueError(f"GOB.Lin yalnız küçük ağlar için: n·d = {n * d} > {_MAX_DIM}")
        a = np.eye(n)
        if self.use_graph:
            g = nx.Graph()
            g.add_nodes_from(range(n))
            for u in range(n):
                g.add_edges_from((u, int(v)) for v in obs.state.neighbors(u))
            a = a + self.coupling * nx.laplacian_matrix(g, nodelist=range(n)).toarray()
        self._m_inv = np.kron(np.linalg.inv(a), np.eye(d))
        self._b = np.zeros(n * d)
        self._d = d

    def select(self, obs: Observation, k: int) -> IntArray:
        x = self._features(obs)
        if self._m_inv is None:
            self._init(obs, x.shape[1])
        d, i = self._d, obs.user_id
        blk = slice(i * d, (i + 1) * d)
        if self.use_graph:
            theta = self._m_inv[blk, :] @ self._b
            m_ii = self._m_inv[blk, blk]
        else:
            m_ii = self._blocks[i]
            theta = m_ii @ self._b[blk]
        bonus = np.sqrt(np.maximum(((x @ m_ii) * x).sum(axis=1), 0.0))
        scores = x @ theta + self.alpha * bonus
        self._pending = (obs.round_idx, x)
        return obs.arm_ids[top_k_indices(scores, k, self._rng)]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        if self._m_inv is None or self._pending is None or self._pending[0] != obs.round_idx:
            raise RuntimeError("update() aynı turun select() çağrısından sonra gelmeli")
        x_all = self._pending[1]
        position = {int(arm): j for j, arm in enumerate(obs.arm_ids)}
        d, i = self._d, obs.user_id
        blk = slice(i * d, (i + 1) * d)
        for arm, r in zip(slate, rewards, strict=True):
            x = x_all[position[int(arm)]]
            if not self.use_graph:
                w = self._blocks[i] @ x
                self._blocks[i] -= np.outer(w, w) / (1.0 + float(x @ w))
                self._b[blk] += float(r) * x
                continue
            u = self._m_inv[:, blk] @ x                         # M⁻¹ φ, φ = e_i ⊗ x
            denom = 1.0 + float(x @ u[blk])
            self._m_inv -= np.outer(u, u) / denom
            self._b[blk] += float(r) * x
        self._pending = None
