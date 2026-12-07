"""NELA (Cheng ve Maghsudi, 2025, "Anomaly Detection in Networked Bandits", arXiv:2508.20076).

Model: kullanıcı u'nun etkin parametresi θ̄_u = Σ_j θ_j W[j, u] + v_u. W sütun-normalize ağ matrisi
(makaledeki oyuncak örnek: W[j, u] = 1/(1 + deg u), j ∈ {u} ∪ N(u)). v_u artık (residual) vektörü: normal
kullanıcılarda 0, anomalide (bot) büyük. Θ ridge ile, V lasso + iki aşamalı eşik + destek üzerinde yeniden
kestirimle öğrenilir; destekte bileşeni olan kullanıcı "anomali" olarak işaretlenir.

Bu sürümde iki uygulama kolaylığı var (ikisi de modeli değiştirmez):
  * Lasso, X̊'in yalnız u_t sütunu dolu olduğu için kullanıcılar arasında AYRIŞIR; kullanıcı başına yeterli
    istatistiklerle (G_u = Σxxᵀ, h_u = Σxr) koordinat inişiyle çözülür.
  * V adımı her turda değil `refresh_every` turda bir yapılır (HANS-θ ile aynı); b, V̂ değişince yeterli
    istatistiklerden tam olarak yeniden kurulur.
Ödül 0/1 tıklama; bağlam x = [içerik konu vektörü; 1] (LinUCB-IND ve GOB.Lin ile aynı). Yoğun (n·d)² matris
tuttuğu için yalnızca küçük ağlar içindir (E11: 100 kullanıcı).
"""
from __future__ import annotations

import numpy as np

from socbandit.agents.utils import top_k_indices
from socbandit.core.interfaces import BanditAgent
from socbandit.core.types import FloatArray, IntArray, Observation

_MAX_DIM = 6000


class NELAAgent(BanditAgent):
    name = "nela"

    def __init__(self, alpha: float = 0.1, ridge_lambda: float = 1.0, lasso_scale: float = 0.02,
                 refresh_every: int = 200, cd_iters: int = 50, use_detection: bool = True) -> None:
        if alpha < 0 or ridge_lambda <= 0 or lasso_scale < 0 or refresh_every < 1:
            raise ValueError("geçersiz NELA parametresi")
        self.alpha, self.ridge_lambda, self.lasso_scale = alpha, ridge_lambda, lasso_scale
        self.refresh_every, self.cd_iters, self.use_detection = refresh_every, cd_iters, use_detection
        self._rng = np.random.default_rng(0)
        self._ready = False
        self._pending: tuple[int, FloatArray] | None = None

    # ---------------------------------------------------------------- kurulum
    def reset(self, rng: np.random.Generator) -> None:
        self._rng, self._ready, self._pending = rng, False, None

    @staticmethod
    def _features(obs: Observation) -> FloatArray:
        v = np.asarray(obs.arm_vectors, dtype=np.float64)
        return np.hstack([v, np.ones((v.shape[0], 1))])

    def _init(self, obs: Observation, d: int) -> None:
        n = obs.state.n_users
        if n * d > _MAX_DIM:
            raise ValueError(f"NELA yalnız küçük ağlar için: n·d = {n * d} > {_MAX_DIM}")
        self._n, self._d = n, d
        self._closed = [np.unique(np.concatenate([[u], np.asarray(obs.state.neighbors(u), dtype=int)]))
                        for u in range(n)]
        self._w = np.zeros((n, n))                                   # W[j, u]; sütun toplamı 1
        for u, c in enumerate(self._closed):
            self._w[c, u] = 1.0 / len(c)
        self._a_inv = np.eye(n * d) / self.ridge_lambda
        self._b = np.zeros(n * d)
        self._theta = np.zeros((n, d))                                # Θ̂ (satır = kullanıcı)
        self._v = np.zeros((n, d))                                    # V̂
        self._gram = np.zeros((n, d, d))
        self._xr = np.zeros((n, d))
        self._t = 0
        self._support = np.zeros((n, d), dtype=bool)
        self._ready = True

    def _idx(self, u: int) -> tuple[IntArray, FloatArray]:
        """z = vec(X̊ Wᵀ)'nin dolu blokları: (indeksler, blok ağırlıkları W[j, u])."""
        c = self._closed[u]
        idx = (c[:, None] * self._d + np.arange(self._d)[None, :]).ravel()
        return idx, self._w[c, u]

    # ---------------------------------------------------------------- seçim
    def select(self, obs: Observation, k: int) -> IntArray:
        x = self._features(obs)
        if not self._ready:
            self._init(obs, x.shape[1])
        u = obs.user_id
        c = self._closed[u]
        theta_bar = self._w[c, u] @ self._theta[c] + self._v[u]
        idx, wts = self._idx(u)
        z = (wts[None, :, None] * x[:, None, :]).reshape(len(x), -1)      # (kol, |C|·d)
        sub = self._a_inv[np.ix_(idx, idx)]
        bonus = np.sqrt(np.maximum(((z @ sub) * z).sum(axis=1), 0.0))
        scores = x @ theta_bar + self.alpha * bonus
        self._pending = (obs.round_idx, x)
        return obs.arm_ids[top_k_indices(scores, k, self._rng)]

    # ---------------------------------------------------------------- güncelleme
    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        if not self._ready or self._pending is None or self._pending[0] != obs.round_idx:
            raise RuntimeError("update() aynı turun select() çağrısından sonra gelmeli")
        x_all = self._pending[1]
        position = {int(arm): j for j, arm in enumerate(obs.arm_ids)}
        u = obs.user_id
        idx, wts = self._idx(u)
        for arm, r in zip(slate, rewards, strict=True):
            x = x_all[position[int(arm)]]
            z = (wts[:, None] * x[None, :]).ravel()
            az = self._a_inv[:, idx] @ z
            self._a_inv -= np.outer(az, az) / (1.0 + float(z @ az[idx]))
            self._b[idx] += z * (float(r) - float(x @ self._v[u]))
            self._gram[u] += np.outer(x, x)
            self._xr[u] += float(r) * x
            self._t += 1
        self._theta = (self._a_inv @ self._b).reshape(self._n, self._d)
        self._pending = None
        if self.use_detection and self._t // len(slate) % self.refresh_every == 0:
            self._refresh()

    def _lambda_t(self) -> float:
        t = max(self._t, 3)
        return self.lasso_scale * float(np.sqrt(2.0 * np.log(t) * np.log(self._n * self._d) / t))

    def _refresh(self) -> None:
        """V adımı: kullanıcı başına lasso → iki aşamalı eşik → destek üzerinde en küçük kareler; sonra b'yi yeniden kur."""
        lam, t = self._lambda_t(), float(self._t)
        theta_bar = self._w.T @ self._theta                           # (n, d): Σ_j W[j,u] θ_j
        resid_corr = self._xr - np.einsum("uij,uj->ui", self._gram, theta_bar)   # Σ x (r − xᵀθ̄)
        v0 = np.zeros_like(self._v)
        half = t * lam / 2.0
        for u in np.flatnonzero(self._gram[:, 0, 0] + self._gram[:, -1, -1] > 0):
            g, gu, v = self._gram[u], resid_corr[u], np.zeros(self._d)
            for _ in range(self.cd_iters):
                change = 0.0
                for j in range(self._d):
                    if g[j, j] <= 1e-12:
                        continue
                    rho = gu[j] - g[j] @ v + g[j, j] * v[j]
                    new = np.sign(rho) * max(abs(rho) - half, 0.0) / g[j, j]
                    change = max(change, abs(new - v[j]))
                    v[j] = new
                if change < 1e-8:
                    break
            v0[u] = v
        j0 = np.abs(v0) > 4.0 * lam
        j1 = j0 & (np.abs(v0) > 4.0 * lam * np.sqrt(max(int(j0.sum()), 1)))
        v_new = np.zeros_like(self._v)
        for u in np.flatnonzero(j1.any(axis=1)):
            s = j1[u]
            gss = self._gram[u][np.ix_(s, s)] + 1e-6 * np.eye(int(s.sum()))
            v_new[u, s] = np.linalg.solve(gss, resid_corr[u, s])
        self._v, self._support = v_new, j1
        # b = Σ_u W[:, u] ⊗ (h_u − G_u v̂_u)
        corrected = self._xr - np.einsum("uij,uj->ui", self._gram, self._v)      # (n, d)
        self._b = (self._w @ corrected).ravel()
        self._theta = (self._a_inv @ self._b).reshape(self._n, self._d)

    # ---------------------------------------------------------------- çıktı
    def flagged_users(self) -> IntArray:
        if not self._ready:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(self._support.any(axis=1)).astype(np.int64)

    def diagnostics(self) -> dict[str, float]:
        if not self._ready:
            return {}
        return {"nela_n_flagged": float(self._support.any(axis=1).sum()),
                "nela_lambda_t": self._lambda_t(),
                "nela_v_norm_mean": float(np.linalg.norm(self._v, axis=1).mean())}
