"""HANS: Homophily-Adaptive Neighbor Shrinkage (kullanıcı başına uyarlanan komşu ağırlığı).

Sabit λ'lı karışım (`neighbor_augmented`) her kullanıcıya aynı komşu ağırlığını verir. E2a bunun iki
bedelini gösterdi: (i) seyreltme — verisi bol kullanıcının kendi kestirimini komşularla sulandırmak,
(ii) yanlış λ — en iyi λ homofiliye ve profil gürültüsüne göre değişir; homofili yokken her λ > 0 zararlı.

Model (hiyerarşik Gauss yaklaşımı; ||·||² ölçeğinde varyanslar):

    p_u = μ + e_u,                 E||e_u||² = V0        (kullanıcılar arası yayılım)
    profil(u) = p_u + gürültü,     varyans τ²            (soğuk kullanıcıda profil yok)
    ĥ_u = p_u + örnekleme,         varyans σ²/n_u        (n_u = tıklama sayısı)
    z_N(u) − μ = ē_N + örnekleme,  örnekleme varyansı v_N(u) = σ²·Σw²/n_v / (Σw)²

Komşu bilgisi önsel ortalamayı kullanıcıya özel hâle getirir (empirik Bayes regresyonu):

    m_N(u) = μ + β_u·(z_N(u) − μ),   β_u = C / (V_N + v_N(u)),   R_u = V0 − β_u·C

    C   = E[(ĥ_u − μ)·(z_N − μ)]   kullanıcı ile komşularının ortak sapması (homofili ölçüsü;
                                  u'nun örnekleme gürültüsü komşularınkinden bağımsız → yansız)
    V_N = E||z_N − μ||² − E[v_N]  komşu ortalamasının gerçek yayılımı

Homofili yoksa C ≈ 0 → β ≈ 0: komşular yok sayılır. Sonra bu önsel, kullanıcının kendi kaynaklarıyla
hassasiyet-ağırlıklı birleştirilir (sonsal ortalama):

    z_u = [m_N/R_u + profil/τ² + n_u·ĥ_u/σ²] / [1/R_u + 1/τ² + n_u/σ²]

Komşu ağırlığı λ_u = β_u·(1/R_u) / toplam hassasiyet: tıklaması az kullanıcıda büyük, veri biriktikçe
küçük (teorideki λ* = v_u / (v_u + d² + v_N) ile aynı yön). Bütün büyüklükler veriden kestirilir:
σ² = 1 − E||p||² (n ≥ 2 kullanıcılarda yansız (n·||ĥ||² − 1)/(n − 1)), μ = ortalama ĥ,
V0 = E||ĥ − μ||² − σ²/n, τ² = E||profil − ĥ||² − σ²/n. Havuz istatistikleri `refresh_every` çağrıda bir
yenilenir; havuzda `min_pool` kullanıcıdan az veri varken komşular kullanılmaz (C = 0, temkinli başlangıç).

Kontrol: `shuffled=True` aynı yöntemi derece-korumalı rastgele yeniden bağlanmış grafta çalıştırır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from socbandit.core.interfaces import ObservableState, UserRepresentation
from socbandit.core.registries import REPRESENTATIONS
from socbandit.core.types import FloatArray

_FLOOR = 1e-6


@dataclass
class PooledStats:
    """Tüm kullanıcılardan havuzlanan kestirimler (bir yenileme anındaki değerler)."""

    sigma2: float          # tek tıklamanın multinom varyansı
    mu: FloatArray         # popülasyon ortalama tercihi
    v0: float              # tercihlerin μ etrafındaki yayılımı
    tau2: float            # profil gürültüsü
    cov: float             # C: kullanıcı–komşu ortak sapması (homofili)
    var_n: float           # V_N: komşu ortalamasının gerçek yayılımı
    n_pool: int = 0        # C'ye katkı veren kullanıcı sayısı


@dataclass
class NeighborSummary:
    mean: FloatArray       # z_N(u): komşu kestirimlerinin (ağırlıklı) ortalaması
    var: float             # v_N(u): bu ortalamanın örnekleme varyansı  Σ w_v²·var_v / (Σ w_v)²
    voters: int            # bilgi taşıyan komşu sayısı


@REPRESENTATIONS.register("hans")
class HANSRepresentation(UserRepresentation):
    """Kullanıcı başına komşu ağırlığı λ_u'yu çevrimiçi kestiren temsil. Ayrıntı: modül belgesi."""

    def __init__(self, shrink_strength: float = 5.0, refresh_every: int = 200, min_pool: int = 20,
                 use_neighbors: bool = True, use_profile: bool = True, neighbor_weighting: str = "equal",
                 lambda_max: float = 1.0, shuffled: bool = False, shuffle_seed: int = 0,
                 neighbor_source: str = "history", obs_variance: str = "multinomial") -> None:
        if shrink_strength < 0 or refresh_every < 1 or min_pool < 1:
            raise ValueError("shrink_strength >= 0, refresh_every >= 1, min_pool >= 1 olmalı")
        if neighbor_weighting not in ("equal", "precision"):
            raise ValueError("neighbor_weighting 'equal' ya da 'precision' olmalı")
        if obs_variance not in ("multinomial", "empirical"):
            raise ValueError("obs_variance 'multinomial' ya da 'empirical' olmalı")
        if neighbor_source not in ("history", "self"):
            raise ValueError("neighbor_source 'history' ya da 'self' olmalı")
        if not 0.0 <= lambda_max <= 1.0:
            raise ValueError("lambda_max [0,1] aralığında olmalı")
        self.shrink_strength, self.refresh_every, self.min_pool = shrink_strength, refresh_every, min_pool
        self.use_neighbors, self.use_profile = use_neighbors, use_profile
        self.neighbor_weighting, self.lambda_max = neighbor_weighting, lambda_max
        self.shuffled, self.shuffle_seed = shuffled, shuffle_seed
        self.neighbor_source = neighbor_source
        self.obs_variance = obs_variance
        self._state_ref: ObservableState | None = None
        self._view: ObservableState | None = None
        self._stats: PooledStats | None = None
        self._calls_since_refresh = 0
        # tanı (diagnostics) sayaçları
        self._n_calls = 0
        self._lambda_sum = 0.0
        self._n_cold_calls = 0
        self._lambda_cold_sum = 0.0
        self._last_lambda = 0.0

    # ───────────────────────── arayüz ─────────────────────────
    def dim(self, n_topics: int) -> int:
        return n_topics

    def represent(self, user_id: int, state: ObservableState) -> FloatArray:
        z, lam = self._estimate(user_id, state)
        self._record(user_id, state, lam)
        return z

    def neighbor_weight(self, user_id: int, state: ObservableState) -> float:
        """λ_u: kullanıcının temsilindeki komşu payı (tanı ve testler için; sayaçları değiştirmez)."""
        return self._estimate(user_id, state)[1]

    def diagnostics(self) -> dict[str, float]:
        s = self._stats
        out = {
            "hans_lambda_mean": self._lambda_sum / self._n_calls if self._n_calls else float("nan"),
            "hans_lambda_noclick_mean": (self._lambda_cold_sum / self._n_cold_calls
                                      if self._n_cold_calls else float("nan")),
            "hans_lambda_last": self._last_lambda,
        }
        if s is not None:
            out.update({"hans_sigma2": s.sigma2, "hans_v0": s.v0, "hans_tau2": s.tau2, "hans_cov": s.cov,
                        "hans_var_n": s.var_n, "hans_beta_pool": s.cov / max(s.var_n, _FLOOR)})
        return out

    # ───────────────────────── kestirim ─────────────────────────
    def estimate_pair(self, user_id: int, state: ObservableState) -> tuple[FloatArray, FloatArray, float]:
        """(komşulu temsil, komşusuz öz-kestirim, λ_u) — havuz istatistikleri tek kez hazırlanır (HANS-G kapısı)."""
        view = self._prepare(state)
        z_nb, lam = self._compute(user_id, state, view, self.use_neighbors)
        z_self, _ = self._compute(user_id, state, view, False)
        return z_nb, z_self, lam

    def _estimate(self, user_id: int, state: ObservableState) -> tuple[FloatArray, float]:
        view = self._prepare(state)
        return self._compute(user_id, state, view, self.use_neighbors)

    def _compute(self, user_id: int, state: ObservableState, view: ObservableState,
                 use_neighbors: bool) -> tuple[FloatArray, float]:
        st = self._stats
        assert st is not None

        prior_mean, prior_prec = st.mu, 1.0 / max(st.v0, _FLOOR)
        beta, z_n = 0.0, None
        if use_neighbors and st.cov > 0.0:
            nb = self._neighbor_summary(user_id, view, st)
            if nb.voters > 0:
                beta = min(st.cov / max(st.var_n + nb.var, _FLOOR), 1.0)
                z_n = nb.mean
                prior_mean = st.mu + beta * (z_n - st.mu)
                prior_prec = 1.0 / max(st.v0 - beta * st.cov, _FLOOR)

        num, total = self._own_evidence(user_id, state, st, prior_prec * prior_mean, prior_prec)

        lam = beta * prior_prec / total if z_n is not None else 0.0
        if lam > self.lambda_max and z_n is not None:
            # komşu payını sınırla: fazlası komşu yerine μ'ye gider
            num = num - (lam - self.lambda_max) * total * (z_n - st.mu)
            lam = self.lambda_max
        z = np.clip(num / total, 0.0, None)
        return np.asarray(z / z.sum(), dtype=np.float64), float(lam)

    def _own_evidence(self, user_id: int, state: ObservableState, st: PooledStats,
                      num: FloatArray, total: float) -> tuple[FloatArray, float]:
        """Önsele kullanıcının kendi kaynaklarını (profil, tıklamalar) hassasiyetle ekler."""
        profile = np.asarray(state.profile(user_id), dtype=np.float64)
        if self.use_profile and _has_profile(profile):
            num = num + profile / max(st.tau2, _FLOOR)
            total += 1.0 / max(st.tau2, _FLOOR)
        history = np.asarray(state.history(user_id), dtype=np.float64)
        n_u = float(history.sum())
        if n_u > 0:
            num = num + history / max(st.sigma2, _FLOOR)          # = n_u·ĥ_u / σ²
            total += n_u / max(st.sigma2, _FLOOR)
        return num, total

    def _self_estimate(self, user_id: int, state: ObservableState, st: PooledStats) -> tuple[FloatArray, float, bool]:
        """Komşusuz öz-kestirim (μ önseli + profil + tıklamalar): (ortalama, varyans, bilgi var mı)."""
        prior_prec = 1.0 / max(st.v0, _FLOOR)
        num, total = self._own_evidence(user_id, state, st, prior_prec * st.mu, prior_prec)
        return num / total, 1.0 / total, total > prior_prec * (1.0 + 1e-9)

    def _neighbor_summary(self, user_id: int, view: ObservableState, st: PooledStats) -> NeighborSummary:
        """Komşu bilgisinin özeti (ortalama, örnekleme varyansı, katkı veren komşu sayısı).

        'history': komşuların ham tıklama dağılımları (v1). 'self': komşuların öz-kestirimleri, profilleri dahil
        (denendi, E2c sonrası teşhis: σ = 0 zararını azaltmadı, artırdı; ablasyon olarak duruyor).
        """
        total = np.zeros(view.n_topics)
        w_sum, w2_var = 0.0, 0.0
        voters = 0
        for neighbor in view.neighbors(user_id):
            v = int(neighbor)
            if self.neighbor_source == "self":
                mean, var, informative = self._self_estimate(v, view, st)
                if not informative:
                    continue
                n_v = float(np.asarray(view.history(v)).sum())
            else:
                h = np.asarray(view.history(v), dtype=np.float64)
                n_v = float(h.sum())
                if n_v <= 0.0:
                    continue
                mean, var = h / n_v, st.sigma2 / n_v
            # 'precision': az veriyle tıklayan komşu daha az oy alır; ağırlık 1'le sınırlı, bot baskın olamaz
            w = n_v / (n_v + self.shrink_strength) if self.neighbor_weighting == "precision" else 1.0
            if w <= 0.0:
                continue
            total += w * mean
            w_sum += w
            w2_var += w * w * var
            voters += 1
        if voters == 0:
            return NeighborSummary(np.full(view.n_topics, 1.0 / view.n_topics), 0.0, 0)
        return NeighborSummary(total / w_sum, w2_var / (w_sum * w_sum), voters)

    # ───────────────────────── havuz istatistikleri ─────────────────────────
    def _prepare(self, state: ObservableState) -> ObservableState:
        if state is not self._state_ref:
            self._state_ref, self._stats = state, None
            self._view = self._make_view(state)
        if self._stats is None or self._calls_since_refresh >= self.refresh_every:
            assert self._view is not None
            self._stats = self._pool(state, self._view)
            self._calls_since_refresh = 0
        self._calls_since_refresh += 1
        assert self._view is not None
        return self._view

    def _make_view(self, state: ObservableState) -> ObservableState:
        if not self.shuffled:
            return state
        from socbandit.features.smoothers import ShuffledNeighborMeanSmoother
        return ShuffledNeighborMeanSmoother(seed=self.shuffle_seed).view(state)

    def _pool(self, state: ObservableState, view: ObservableState) -> PooledStats:
        d = state.n_topics
        hists: list[tuple[int, FloatArray, float]] = []
        sig: list[float] = []
        for u in range(state.n_users):
            h = np.asarray(state.history(u), dtype=np.float64)
            n = float(h.sum())
            if n <= 0:
                continue
            h_hat = h / n
            hists.append((u, h_hat, n))
            if n >= 2:
                sig.append(self._per_obs_variance(state, u, h_hat, n))
        enough = len(hists) >= self.min_pool
        sigma2 = max(float(np.mean(sig)), _FLOOR) if len(sig) >= self.min_pool else 1.0 - 1.0 / d
        mu = np.mean([h for _, h, _ in hists], axis=0) if enough else np.full(d, 1.0 / d)
        v0s, taus, covs, vns = [], [], [], []
        for u, h_hat, n in hists:
            dev = h_hat - mu
            v0s.append(float(dev @ dev) - sigma2 / n)
            profile = np.asarray(state.profile(u), dtype=np.float64)
            if _has_profile(profile):
                taus.append(float(np.sum((profile - h_hat) ** 2)) - sigma2 / n)
        v0 = max(float(np.mean(v0s)), _FLOOR) if enough else sigma2 / 2.0
        tau2 = max(float(np.mean(taus)), _FLOOR) if len(taus) >= self.min_pool else v0
        base = PooledStats(sigma2, mu, v0, tau2, 0.0, v0)    # komşu özetleri için (öz-kestirim bunlarla)
        if self.use_neighbors:
            for u, h_hat, _n in hists:
                nb = self._neighbor_summary(u, view, base)
                if nb.voters > 0:
                    dev, dn = h_hat - mu, nb.mean - mu
                    covs.append(float(dev @ dn))
                    vns.append(float(dn @ dn) - nb.var)
        if len(covs) >= self.min_pool:
            cov, var_n = max(float(np.mean(covs)), 0.0), max(float(np.mean(vns)), _FLOOR)
            cov = min(cov, v0)                                   # |β·C| ≤ V0: önsel varyansı negatif olamaz
        else:
            cov, var_n = 0.0, v0
        return PooledStats(sigma2, mu, v0, tau2, cov, var_n, len(covs))

    def _per_obs_variance(self, state: ObservableState, u: int, h_hat: FloatArray, n: float) -> float:
        """Tek bir gözlemin yayılımı E||x − p||² için yansız kestirim (n ≥ 2).

        'multinomial' (v1, E2c/E2d'de doğrulanan): her gözlemin ||x||² = 1 olduğunu varsayar (tek-sıcak tıklama):
            (n − n·||ĥ||²) / (n − 1).
        'empirical': gerçek kare norm toplamını (S = Σ||x_i||²) kullanır: (S − n·||ĥ||²) / (n − 1).
            Gözlemler tek-sıcak ise ikisi özdeştir; karışım vektörlerinde (içerik konu karışımları, arkadaş
            profilleri) 'multinomial' yayılımı olduğundan büyük gösterir.
        """
        s = state.history_sq(u) if self.obs_variance == "empirical" else None
        s = n if s is None else s
        return (s - n * float(h_hat @ h_hat)) / (n - 1.0)

    def _record(self, user_id: int, state: ObservableState, lam: float) -> None:
        self._n_calls += 1
        self._lambda_sum += lam
        self._last_lambda = lam
        if float(np.asarray(state.history(user_id)).sum()) <= 0.0:
            self._n_cold_calls += 1
            self._lambda_cold_sum += lam


def _has_profile(profile: FloatArray) -> bool:
    """Soğuk kullanıcının profili düzgün dağılımdır (bilgi yok); onu kaynak saymayız."""
    return not np.allclose(profile, 1.0 / profile.size)
