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
    """(İsteğe bağlı) GLM-UCB / çevrimiçi lojistik: sigmoid tıklama modelinde model sapmasını azaltır."""

    name = "logistic_ucb"

    def __init__(self, context_builder: ContextBuilder, alpha: float = 1.0, learning_rate: float = 0.1) -> None:
        self.builder, self.alpha, self.learning_rate = context_builder, alpha, learning_rate

    def reset(self, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def select(self, obs: Observation, k: int) -> IntArray:
        raise NotImplementedError

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        raise NotImplementedError
