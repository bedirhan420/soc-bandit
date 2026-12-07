"""HANS-θ: kullanıcı başına doğrusal model + homofiliye duyarlı, uyarlamalı graf önseli (empirik Bayes).

Neden: LinUCB-IND (kullanıcı başına θ_i) bu ortamda paylaşımlı-θ LinUCB'yi belirgin biçimde geçiyor; graf bilgisini
güçlü bir temel modelin ÜSTÜNE koymak gerekiyor. HANS fikri (komşu bilgisine ne kadar güvenileceğini veriden kestirmek)
burada temsil uzayından PARAMETRE uzayına taşınır.

Model (x = [konu vektörü ; 1], d = n_topics + 1; q_i = gözlenen profil, ortalamadan farkı):
    y = θ_iᵀx + ε,  ε ~ (0, σ²);      θ_i ~ N(m_i, Σ)        (Σ TAM kovaryans: kullanıcılar bazı yönlerde çok,
                                                              bazılarında az farklılaşır; skaler τ² bunu göremez)
    m_i = μ + B·q_i + β·δ_N(i)        δ_j = θ̂_j − (μ + B q_j): profilin açıklamadığı kişisel sapma
    θ̂_i = (Λ + G_i)⁻¹(Λ m_i + g_i),  Λ = σ²Σ⁻¹,  G_i = Σ x xᵀ,  g_i = Σ y x
    skor = θ̂_iᵀx + α·sqrt(xᵀ(Λ + G_i)⁻¹x)

Havuzlama (her `refresh_every` turda): μ, B, Σ, σ² hiyerarşik doğrusal modelin EM algoritmasıyla (önceki tazelemeden
sıcak başlangıç, `em_iters` adım). β, marjinal olabilirliği en büyükleyen değer ({0; 0,1; …; 1}); β > 0 ancak
olabilirliği BIC cezası ½·log(n) kadar artırırsa seçilir (homofili yoksa β = 0).

`neighbor_mode`: "adaptive" (HANS-θ), "none" (β = 0: graf YOK, hiyerarşik model), "fixed" (β = fixed_beta).
`shuffled=True`: komşular derece-korumalı rastgele yeniden bağlanmış graftan (sosyal katkı kontrolü).
`use_profile=False`: B = 0 (profil ablasyonu).
`robust_nu=ν`: sağlam havuzlama (Student-t ağırlıkları w = (ν+d)/(ν+D²), D² = Mahalanobis sapması): aykırı
kullanıcılar (ör. botlar) nüfus kestirimine ve komşu ortalamasına daha az katılır. None = kapalı (E6'da doğrulanan sürüm).
`n_components=K`: K bileşenli karışım önseli (EM; tek bileşene göre BIC ile kazanmazsa tek bileşen). Benzer davranan
bot grubu ayrı bileşene düşer ve gerçek kullanıcıların önselini kaydıramaz.
`neighbor_weighting="inv_degree"`: komşu j'nin ağırlığı 1/derece_j (GNN normalizasyonu gibi); hub'a yerleşen botların
komşu ortalamasındaki payını azaltır.
Geliştirme notu (yalnız 900–902 tohumları): moment kestirimi (ν patlaması) → olabilirlik; skaler τ² → tam Σ (EM).
"""
from __future__ import annotations

import numpy as np

from socbandit.agents.utils import top_k_indices
from socbandit.core.interfaces import BanditAgent
from socbandit.core.types import FloatArray, IntArray, Observation

_FLOOR = 1e-6


class HANSThetaAgent(BanditAgent):
    name = "hans_theta"

    def __init__(self, alpha: float = 0.5, neighbor_mode: str = "adaptive", fixed_beta: float = 0.5,
                 refresh_every: int = 200, min_obs: int = 10, min_pool: int = 20, default_lambda: float = 1.0,
                 shuffled: bool = False, shuffle_seed: int = 0, use_profile: bool = True,
                 profile_ridge: float = 1.0, em_iters: int = 5, robust_nu: float | None = None,
                 neighbor_weighting: str = "uniform", n_components: int = 1) -> None:
        if neighbor_mode not in ("adaptive", "none", "fixed"):
            raise ValueError("neighbor_mode: adaptive | none | fixed")
        if not 0.0 <= fixed_beta <= 1.0:
            raise ValueError("fixed_beta [0,1] aralığında olmalı")
        self.alpha, self.neighbor_mode, self.fixed_beta = alpha, neighbor_mode, fixed_beta
        self.refresh_every, self.min_obs, self.min_pool = refresh_every, min_obs, min_pool
        self.default_lambda, self.shuffled, self.shuffle_seed = default_lambda, shuffled, shuffle_seed
        self.use_profile, self.profile_ridge, self.em_iters = use_profile, profile_ridge, em_iters
        if robust_nu is not None and robust_nu <= 0:
            raise ValueError("robust_nu > 0 olmalı (None = kapalı)")
        self.robust_nu = robust_nu
        if neighbor_weighting not in ("uniform", "inv_degree"):
            raise ValueError("neighbor_weighting: uniform | inv_degree")
        self.neighbor_weighting = neighbor_weighting
        if n_components < 1:
            raise ValueError("n_components ≥ 1")
        self.n_components = n_components
        self.reset(np.random.default_rng(0))

    # ------------------------------------------------------------------ durum
    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._G: FloatArray | None = None
        self._pending: tuple[int, FloatArray] | None = None
        self._calls = 0
        self._neighbors: list[IntArray] | None = None
        self._stats: dict[str, object] | None = None
        self._lam_log: list[float] = []
        self._beta_log: list[float] = []

    def _init(self, obs: Observation, d: int) -> None:
        n = obs.state.n_users
        self._d, self._n = d, n
        self._G = np.zeros((n, d, d))
        self._g = np.zeros((n, d))
        self._yy = np.zeros(n)
        self._cnt = np.zeros(n, dtype=np.int64)
        if self.shuffled:
            from socbandit.features.smoothers import ShuffledNeighborMeanSmoother
            view = ShuffledNeighborMeanSmoother(seed=self.shuffle_seed).view(obs.state)
            self._neighbors = [np.asarray(view.neighbors(u), dtype=np.int64) for u in range(n)]
        else:
            self._neighbors = [np.asarray(obs.state.neighbors(u), dtype=np.int64) for u in range(n)]
        self._deg = np.maximum(np.array([nb.size for nb in self._neighbors], dtype=np.float64), 1.0)
        prof = np.array([np.asarray(obs.state.profile(u), dtype=np.float64) for u in range(n)])
        self._q = prof - prof.mean(axis=0) if self.use_profile else np.zeros((n, 0))
        self._stats = self._default_stats()

    def _default_stats(self) -> dict[str, object]:
        d = self._d
        return {"theta_pool": np.zeros(d), "sigma2": 1.0, "tau2": 1.0 / self.default_lambda, "cov": 0.0,
                "var_n": 1.0, "delta": np.zeros((self._n, d)), "nu": np.full(self._n, np.inf),
                "ok": np.zeros(self._n, dtype=bool), "pooled": False,
                "B": np.zeros((d, self._q.shape[1])), "beta": 0.0}

    @staticmethod
    def _features(obs: Observation) -> FloatArray:
        v = np.asarray(obs.arm_vectors, dtype=np.float64)
        return np.hstack([v, np.ones((v.shape[0], 1))])

    # ------------------------------------------------------------------ havuzlama (empirik Bayes, EM)
    def _loglik_users(self, active: IntArray, m: FloatArray, sigma2: float, prec: FloatArray) -> FloatArray:
        """Kullanıcı başına log p(y_i | θ_i ~ N(m_i, σ²·prec⁻¹)) yeterli istatistiklerle (2π sabiti hariç).

        prec = Λ = σ²Σ⁻¹: (d×d, herkes için ortak) ya da (n×d×d, kullanıcı başına). Woodbury: log det(σ²I + XΣXᵀ) =
        n log σ² + log det(Λ + G) − log det Λ;  karesel = [r·r − (Xᵀr)ᵀ(Λ + G)⁻¹(Xᵀr)] / σ².
        """
        G, g, yy, n = self._G[active], self._g[active], self._yy[active], self._cnt[active]
        P = prec if prec.ndim == 3 else prec[None]
        A = P + G
        inv = np.linalg.inv(A)
        logdet = np.linalg.slogdet(A)[1] - np.linalg.slogdet(P)[1]
        Gm = np.einsum("nij,nj->ni", G, m)
        rr = yy - 2 * np.einsum("ni,ni->n", m, g) + np.einsum("ni,ni->n", m, Gm)
        xr = g - Gm
        quad = (rr - np.einsum("ni,nij,nj->n", xr, inv, xr)) / sigma2
        return -0.5 * (n * np.log(sigma2) + logdet + quad)

    def _loglik(self, active: IntArray, m: FloatArray, sigma2: float, prec: FloatArray) -> float:
        return float(np.sum(self._loglik_users(active, m, sigma2, prec)))

    def _posterior(self, active: IntArray, m: FloatArray, prec: FloatArray) -> tuple[FloatArray, FloatArray]:
        """θ̂_i = (Λ + G_i)⁻¹(Λ m_i + g_i) ve (Λ + G_i)⁻¹ (Λ ortak ya da kullanıcı başına)."""
        P = prec if prec.ndim == 3 else np.broadcast_to(prec, (active.size,) + prec.shape)
        inv = np.linalg.inv(P + self._G[active])
        mean = np.einsum("nij,nj->ni", inv, np.einsum("nij,nj->ni", P, m) + self._g[active])
        return mean, inv

    def _mixture(self, active: IntArray, Z: FloatArray, coef1: FloatArray, Sigma1: FloatArray, sigma2: float,
                 post1: FloatArray) -> dict | None:
        """K bileşenli karışım önseli (EM). Tek bileşene göre BIC ile kazanmazsa None.

        Botlar aynı hedefi öne çıkardığı için birbirine benzer ve ayrı bir bileşen oluşturur; böylece gerçek
        kullanıcıların önselini (μ, B, Σ) kaydıramaz. Gerçek kullanıcıların zevk grupları da ayrışabilir.
        """
        K, d, na = self.n_components, self._d, active.size
        if na < K * self.min_pool:
            return None
        dev = post1 - Z @ coef1
        # deterministik k-means++ benzeri başlangıç: en uzak noktalar
        centers = [dev.mean(axis=0)]
        for _ in range(1, K):
            dist = np.min([np.sum((dev - c) ** 2, axis=1) for c in centers], axis=0)
            centers.append(dev[int(np.argmax(dist))])
        centers = np.array(centers)
        for _ in range(10):
            assign = np.argmin(((dev[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            centers = np.array([dev[assign == k].mean(axis=0) if np.any(assign == k) else centers[k] for k in range(K)])
        coefs = [coef1.copy() for _ in range(K)]
        for k in range(K):
            coefs[k][0] = coefs[k][0] + centers[k]
        Sigmas = [Sigma1.copy() for _ in range(K)]
        pis = np.array([max(np.mean(assign == k), 1e-3) for k in range(K)])
        pis /= pis.sum()
        pen = self.profile_ridge * np.eye(Z.shape[1]); pen[0, 0] = 0.0
        N = float(self._cnt[active].sum())
        G = self._G[active]
        sig = np.full(K, sigma2)                                       # bileşen başına gürültü düzeyi
        n_obs = self._cnt[active].astype(np.float64)
        for _ in range(2 * self.em_iters):
            L = np.stack([self._loglik_users(active, Z @ coefs[k], sig[k], sig[k] * np.linalg.inv(Sigmas[k]))
                          + np.log(pis[k]) for k in range(K)])
            L -= L.max(axis=0, keepdims=True)
            resp = np.exp(L)
            resp /= resp.sum(axis=0, keepdims=True)
            for k in range(K):
                r = resp[k]
                prec = sig[k] * np.linalg.inv(Sigmas[k])
                post, inv = self._posterior(active, Z @ coefs[k], prec)
                P = sig[k] * inv
                Zr = Z * r[:, None]
                coefs[k] = np.linalg.solve(Zr.T @ Z + pen, Zr.T @ post)
                dv = post - Z @ coefs[k]
                Sigmas[k] = ((dv * r[:, None]).T @ dv + np.einsum("n,nij->ij", r, P)) / max(r.sum(), 1e-9) \
                    + _FLOOR * np.eye(d)
                rss = (self._yy[active] - 2 * np.einsum("ni,ni->n", post, self._g[active])
                       + np.einsum("ni,nij,nj->n", post, G, post) + np.einsum("nij,nji->n", G, P))
                sig[k] = max(float(np.sum(r * rss)) / max(float(np.sum(r * n_obs)), 1.0), _FLOOR)
            pis = np.maximum(resp.mean(axis=1), 1e-6)
            pis /= pis.sum()
        Lk = np.stack([self._loglik_users(active, Z @ coefs[k], sig[k], sig[k] * np.linalg.inv(Sigmas[k]))
                       + np.log(pis[k]) for k in range(K)])
        mx = Lk.max(axis=0)
        ll_k = float(np.sum(mx + np.log(np.exp(Lk - mx).sum(axis=0))))
        ll_1 = self._loglik(active, Z @ coef1, self._sigma2_1, self._sigma2_1 * np.linalg.inv(Sigma1))
        n_extra = (K - 1) * (Z.shape[1] * d + d * (d + 1) // 2 + 2)
        if ll_k - ll_1 <= 0.5 * n_extra * np.log(na):
            return None
        return {"coefs": coefs, "Sigmas": Sigmas, "pis": pis, "resp": Lk.argmax(axis=0), "sig": sig}

    def _nb_mean(self, delta: FloatArray, nb: IntArray) -> FloatArray:
        ww = np.ones(nb.size)
        w = getattr(self, "_w", None)
        if self.robust_nu is not None and w is not None:
            ww = ww * w[nb]
        if self.neighbor_weighting == "inv_degree":          # hub'ların (ve hub'a yerleşmiş botların) etkisi azalır
            ww = ww / self._deg[nb]
        return (ww[:, None] * delta[nb]).sum(axis=0) / max(float(ww.sum()), _FLOOR)

    def _neighbor_dev(self, delta: FloatArray, has: FloatArray) -> FloatArray:
        dn = np.zeros_like(delta)
        for i in range(self._n):
            nb = self._neighbors[i]
            nb = nb[has[nb]] if nb.size else nb
            if nb.size:
                dn[i] = self._nb_mean(delta, nb)
        return dn

    def _refresh(self) -> None:
        d, n = self._d, self._n
        st = self._default_stats()
        theta_pool = np.linalg.solve(self._G.sum(axis=0) + np.eye(d), self._g.sum(axis=0))
        st["theta_pool"] = theta_pool
        active = np.flatnonzero(self._cnt > 0)
        if active.size < self.min_pool:
            self._stats = st
            return
        N = float(self._cnt[active].sum())
        q = self._q[active]
        Z = np.hstack([np.ones((active.size, 1)), q])               # önsel ortalaması: μ + B·profil
        prev = self._stats if (self._stats and self._stats.get("pooled")) else None
        sigma2 = prev["sigma2"] if prev else max(float(self._yy[active].sum() / N) * 0.5, _FLOOR)
        Sigma = prev["Sigma"] if prev else np.eye(d) * 0.1
        coef = prev["coef"] if prev else np.vstack([theta_pool[None], np.zeros((q.shape[1], d))])
        w = np.ones(active.size)                                        # sağlam havuzlama ağırlıkları
        for _ in range(self.em_iters):
            m = Z @ coef
            prec = sigma2 * np.linalg.inv(Sigma)
            post, inv = self._posterior(active, m, prec)
            P = sigma2 * inv                                           # sonsal kovaryans
            if self.robust_nu is not None:
                # Student-t önseli gibi: Mahalanobis sapması büyük (aykırı, ör. bot) kullanıcının havuza etkisi azalır.
                s_inv = np.linalg.inv(Sigma)
                dv = post - m
                d2 = np.einsum("ni,ij,nj->n", dv, s_inv, dv) + np.einsum("ij,nji->n", s_inv, P)
                w = (self.robust_nu + d) / (self.robust_nu + d2)
            # M adımı: önsel ortalaması (ağırlıklı ridge'li çok çıktılı regresyon; sabit terim cezasız)
            pen = self.profile_ridge * np.eye(Z.shape[1]); pen[0, 0] = 0.0
            Zw = Z * w[:, None]
            coef = np.linalg.solve(Zw.T @ Z + pen, Zw.T @ post)
            m = Z @ coef
            dev = post - m
            Sigma = ((dev * w[:, None]).T @ dev + np.einsum("n,nij->ij", w, P)) / active.size + _FLOOR * np.eye(d)
            G = self._G[active]
            rss = (self._yy[active] - 2 * np.einsum("ni,ni->n", post, self._g[active])
                   + np.einsum("ni,nij,nj->n", post, G, post) + np.einsum("nij,nji->n", G, P))
            sigma2 = max(float(rss.sum() / N), _FLOOR)
        m0 = Z @ coef
        prec = sigma2 * np.linalg.inv(Sigma)
        post, _ = self._posterior(active, m0, prec)
        comp = np.zeros(n, dtype=np.int64)
        mix = None
        if self.n_components > 1:
            self._sigma2_1 = sigma2
            mix = self._mixture(active, Z, coef, Sigma, sigma2, post)
        if mix is not None:
            sig = mix["sig"]
            precs = [sig[k] * np.linalg.inv(Sk) for k, Sk in enumerate(mix["Sigmas"])]
            comp[:] = int(np.argmax(mix["pis"]))                       # etkinsiz (verisiz) kullanıcı: en büyük bileşen
            comp[active] = mix["resp"]
            ca = comp[active]
            m0 = np.stack([Z[j] @ mix["coefs"][ca[j]] for j in range(active.size)])
            prec = np.stack([precs[c] for c in ca])
            post, _ = self._posterior(active, m0, prec)
            sigma2 = sig[ca]                                           # kullanıcı başına (kendi bileşeninin) σ²
            coef = mix["coefs"][int(np.argmax(mix["pis"]))]
            Sigma = mix["Sigmas"][int(np.argmax(mix["pis"]))]
        delta = np.zeros((n, d))
        has = np.zeros(n, dtype=bool)
        has[active] = True
        delta[active] = post - m0                                       # profil sonrası kişisel sapma
        wfull = np.zeros(n)
        wfull[active] = w
        self._w = wfull
        beta = 0.0
        if self.neighbor_mode != "none":
            dn_a = self._neighbor_dev(delta, has)[active]
            betas = [self.fixed_beta] if self.neighbor_mode == "fixed" else np.linspace(0.0, 1.0, 11)
            cand = []
            for b in betas:
                # BIC cezası: komşu terimi (tek ek parametre) ancak olabilirliği ½·log(n) kadar artırırsa seçilir.
                pen_b = 0.5 * np.log(active.size) if (b > 0 and self.neighbor_mode == "adaptive") else 0.0
                cand.append((self._loglik(active, m0 + b * dn_a, sigma2, prec) - pen_b, float(b)))
            beta = max(cand)[1]
        s_major = float(np.median(sigma2)) if np.ndim(sigma2) else float(sigma2)
        if mix is not None:
            s_major = float(mix["sig"][int(np.argmax(mix["pis"]))])
        st.update(theta_pool=coef[0], B=coef[1:].T, coef=coef, sigma2=s_major, Sigma=Sigma,
                  prec=s_major * np.linalg.inv(Sigma), tau2=float(np.trace(Sigma) / d), beta=beta, delta=delta,
                  ok=has, pooled=True, comp=comp, n_comp=1 if mix is None else self.n_components,
                  mix=None if mix is None else {"coefs": mix["coefs"], "precs": precs, "pis": mix["pis"]})
        self._stats = st

    def _prior(self, i: int) -> tuple[FloatArray, FloatArray, float]:
        st = self._stats
        m = np.asarray(st["theta_pool"]) + np.asarray(st["B"]) @ self._q[i]
        if not st["pooled"]:
            return m, self.default_lambda * np.eye(self._d), 0.0
        prec = st["prec"]
        if st.get("mix") is not None:
            c = int(st["comp"][i])
            cf = st["mix"]["coefs"][c]
            m = cf[0] + cf[1:].T @ self._q[i]
            prec = st["mix"]["precs"][c]
        beta = float(st.get("beta", 0.0))
        if beta > 0:
            nb = self._neighbors[i]
            nb = nb[st["ok"][nb]] if nb.size else nb
            if nb.size:
                m = m + beta * self._nb_mean(st["delta"], nb)
            else:
                beta = 0.0
        return m, prec, beta

    # ------------------------------------------------------------------ haydut
    def select(self, obs: Observation, k: int) -> IntArray:
        x = self._features(obs)
        if self._G is None:
            self._init(obs, x.shape[1])
        if self._calls % self.refresh_every == 0:
            self._refresh()
        self._calls += 1
        i = obs.user_id
        m, prec, beta = self._prior(i)
        a_inv = np.linalg.inv(prec + self._G[i])
        theta = a_inv @ (prec @ m + self._g[i])
        lam = float(np.trace(prec) / self._d)
        bonus = np.sqrt(np.maximum(((x @ a_inv) * x).sum(axis=1), 0.0))
        scores = x @ theta + self.alpha * bonus
        self._lam_log.append(lam)
        self._beta_log.append(beta)
        self._pending = (obs.round_idx, x)
        return obs.arm_ids[top_k_indices(scores, k, self._rng)]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        if self._G is None or self._pending is None or self._pending[0] != obs.round_idx:
            raise RuntimeError("update() aynı turun select() çağrısından sonra gelmeli")
        x_all = self._pending[1]
        position = {int(arm): j for j, arm in enumerate(obs.arm_ids)}
        i = obs.user_id
        for arm, r in zip(slate, rewards, strict=True):
            x = x_all[position[int(arm)]]
            self._G[i] += np.outer(x, x)
            self._g[i] += float(r) * x
            self._yy[i] += float(r) ** 2
            self._cnt[i] += 1
        self._pending = None

    def diagnostics(self) -> dict[str, float]:
        st = self._stats or {}
        return {"htheta_beta_mean": float(np.mean(self._beta_log)) if self._beta_log else 0.0,
                "htheta_lambda_median": float(np.median(self._lam_log)) if self._lam_log else 0.0,
                "htheta_sigma2": float(st.get("sigma2", 0.0)), "htheta_tau2": float(st.get("tau2", 0.0)),
                "htheta_beta_pool": float(st.get("beta", 0.0)), "htheta_n_comp": float(st.get("n_comp", 1))}
