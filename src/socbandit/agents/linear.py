"""Bağlamsal doğrusal haydutlar (LinUCB, Li et al. 2010) + isteğe bağlı lojistik UCB."""
from __future__ import annotations

import numpy as np

from socbandit.agents.utils import top_k_indices
from socbandit.core.interfaces import BanditAgent, ContextBuilder, SampleWeighter
from socbandit.core.types import FloatArray, IntArray, Observation


class RidgeState:
    """Paylaşılan parametreli ridge durumu: A = λI + Σ w·x xᵀ,  b = Σ w·r·x.

    Sherman–Morrison ile A⁻¹ artımlı güncellenir (O(d²) / gözlem).
    """

    def __init__(self, dim: int, ridge_lambda: float) -> None:
        self.dim = dim
        self.a_inv: FloatArray = np.eye(dim) / ridge_lambda
        self.b: FloatArray = np.zeros(dim)

    @property
    def theta(self) -> FloatArray:
        return self.a_inv @ self.b

    def radius(self, x: FloatArray) -> float:
        """sqrt(xᵀ A⁻¹ x) — güven yarıçapı."""
        return float(np.sqrt(max(float(x @ self.a_inv @ x), 0.0)))

    def update(self, x: FloatArray, reward: float, weight: float = 1.0) -> None:
        """A⁻¹ ← A⁻¹ − w·(A⁻¹x)(A⁻¹x)ᵀ / (1 + w·xᵀA⁻¹x);  b ← b + w·r·x."""
        ax = self.a_inv @ x
        denominator = 1.0 + weight * float(x @ ax)
        self.a_inv = self.a_inv - (weight / denominator) * np.outer(ax, ax)
        self.b = self.b + weight * reward * x


class LinUCBAgent(BanditAgent):
    """score(a) = θᵀx_a + α·sqrt(x_aᵀ A⁻¹ x_a).

    Bağımlılıklar enjekte edilir (DIP): ContextBuilder (ağ bilgisi var/yok burada belirlenir),
    SampleWeighter (savunma var/yok). Ağ destekli LinUCB ayrı sınıf DEĞİL, farklı bir builder'dır.

    ÖNEMLİ: update() özellikleri yeniden KURMAZ; select()'te kurulan matrisi kullanır. Ortam tıklamayı
    step()'te gözlenen duruma yazdığı için yeniden kurmak ödülü bağlama sızdırırdı (geleceği görmek).
    """

    name = "linucb"

    def __init__(self, context_builder: ContextBuilder, alpha: float = 1.0, ridge_lambda: float = 1.0,
                 weighter: SampleWeighter | None = None) -> None:
        from socbandit.agents.weighters import UniformWeighter

        self.builder, self.alpha, self.ridge_lambda = context_builder, alpha, ridge_lambda
        self.weighter: SampleWeighter = weighter or UniformWeighter()
        self._rng = np.random.default_rng(0)
        self._ridge: RidgeState | None = None
        self._pending: tuple[int, FloatArray] | None = None     # (tur, select'te kurulan X)

    def reset(self, rng: np.random.Generator) -> None:
        self._rng, self._ridge, self._pending = rng, None, None   # boyut ilk gözlemde (lazy) belirlenir

    def select(self, obs: Observation, k: int) -> IntArray:
        features = self.builder.build(obs)
        if self._ridge is None:
            self._ridge = RidgeState(features.shape[1], self.ridge_lambda)
        ridge = self._ridge
        bonus = np.sqrt(np.maximum(((features @ ridge.a_inv) * features).sum(axis=1), 0.0))
        scores = features @ ridge.theta + self.alpha * bonus
        self._pending = (obs.round_idx, features)
        return obs.arm_ids[top_k_indices(scores, k, self._rng)]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        if self._ridge is None or self._pending is None or self._pending[0] != obs.round_idx:
            raise RuntimeError("update() aynı turun select() çağrısından sonra gelmeli")
        features = self._pending[1]
        position = {int(arm): i for i, arm in enumerate(obs.arm_ids)}
        rows = [features[position[int(arm)]] for arm in slate]
        # Cheng 2025: ağırlıklar tur BAŞINDAKİ M_{t-1}'den hesaplanır; önce hepsi, sonra güncelleme.
        weights = [self.weighter.weight(x, self._ridge.radius(x)) for x in rows]
        for x, reward, weight in zip(rows, rewards, weights, strict=True):
            self._ridge.update(x, float(reward), weight)
        self._pending = None

    def diagnostics(self) -> dict[str, float]:
        """Temsil tanı veriyorsa (HANS) onu iletir."""
        rep = getattr(self.builder, "representation", None)
        diag = getattr(rep, "diagnostics", None)
        return dict(diag()) if callable(diag) else {}


class LogisticUCBAgent(BanditAgent):
    """Lojistik UCB (çevrimiçi Laplace yaklaşımı; Chapelle ve Li, 2011'deki lojistik güncellemenin tam matrisli hâli).

    Tıklama modeli p = σ(θᵀx). Sonsal ≈ N(m, H⁻¹), H = λI + Σ p(1−p)·x xᵀ. Her gözlemde tek Newton adımı:
        H ← H + p(1−p)·x xᵀ  (Sherman–Morrison),   m ← m + η·H⁻¹x·(r − p)
    Skor (logit uzayında, σ tekdüze olduğu için sıralama aynı): mᵀx + α·sqrt(xᵀH⁻¹x).
    LinUCB ile aynı bağlam kurucuyu kullanır; tek fark ödül modelinin doğrusal değil lojistik olması (AS1, H1b).
    """

    name = "logistic_ucb"

    def __init__(self, context_builder: ContextBuilder, alpha: float = 1.0, learning_rate: float = 1.0,
                 ridge_lambda: float = 1.0, min_curvature: float = 0.01) -> None:
        if learning_rate <= 0 or ridge_lambda <= 0:
            raise ValueError("learning_rate ve ridge_lambda pozitif olmalı")
        self.builder, self.alpha, self.learning_rate = context_builder, alpha, learning_rate
        self.ridge_lambda, self.min_curvature = ridge_lambda, min_curvature
        self._rng = np.random.default_rng(0)
        self._h_inv: FloatArray | None = None
        self._mean: FloatArray | None = None
        self._pending: tuple[int, FloatArray] | None = None

    def reset(self, rng: np.random.Generator) -> None:
        self._rng, self._h_inv, self._mean, self._pending = rng, None, None, None

    def select(self, obs: Observation, k: int) -> IntArray:
        features = self.builder.build(obs)
        if self._h_inv is None:
            self._h_inv = np.eye(features.shape[1]) / self.ridge_lambda
            self._mean = np.zeros(features.shape[1])
        assert self._mean is not None
        bonus = np.sqrt(np.maximum(((features @ self._h_inv) * features).sum(axis=1), 0.0))
        scores = features @ self._mean + self.alpha * bonus
        self._pending = (obs.round_idx, features)
        return obs.arm_ids[top_k_indices(scores, k, self._rng)]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        if self._h_inv is None or self._mean is None or self._pending is None \
                or self._pending[0] != obs.round_idx:
            raise RuntimeError("update() aynı turun select() çağrısından sonra gelmeli")
        features = self._pending[1]
        position = {int(arm): i for i, arm in enumerate(obs.arm_ids)}
        for arm, reward in zip(slate, rewards, strict=True):
            x = features[position[int(arm)]]
            p = float(1.0 / (1.0 + np.exp(-np.clip(x @ self._mean, -30.0, 30.0))))
            w = max(p * (1.0 - p), self.min_curvature)
            hx = self._h_inv @ x
            self._h_inv = self._h_inv - (w / (1.0 + w * float(x @ hx))) * np.outer(hx, hx)
            self._mean = self._mean + self.learning_rate * (self._h_inv @ x) * (float(reward) - p)
        self._pending = None

    @property
    def theta(self) -> FloatArray:
        if self._mean is None:
            raise RuntimeError("henüz gözlem yok")
        return self._mean
