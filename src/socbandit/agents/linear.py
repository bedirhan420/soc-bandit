"""Bağlamsal doğrusal haydutlar (LinUCB, Li et al. 2010) + isteğe bağlı lojistik UCB."""
from __future__ import annotations

import numpy as np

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
        raise NotImplementedError  # TODO(Hafta 4)

    def update(self, x: FloatArray, reward: float, weight: float = 1.0) -> None:
        """A⁻¹ ← A⁻¹ − w·(A⁻¹x)(A⁻¹x)ᵀ / (1 + w·xᵀA⁻¹x);  b ← b + w·r·x."""
        raise NotImplementedError  # TODO(Hafta 4)


class LinUCBAgent(BanditAgent):
    """score(a) = θᵀx_a + α·sqrt(x_aᵀ A⁻¹ x_a).

    Bağımlılıklar enjekte edilir (DIP): ContextBuilder (ağ bilgisi var/yok burada belirlenir),
    SampleWeighter (savunma var/yok). Ağ destekli LinUCB ayrı sınıf DEĞİL, farklı bir builder'dır.
    """

    name = "linucb"

    def __init__(self, context_builder: ContextBuilder, alpha: float = 1.0, ridge_lambda: float = 1.0,
                 weighter: SampleWeighter | None = None) -> None:
        from socbandit.agents.weighters import UniformWeighter

        self.builder, self.alpha, self.ridge_lambda = context_builder, alpha, ridge_lambda
        self.weighter: SampleWeighter = weighter or UniformWeighter()
        self._rng = np.random.default_rng(0)
        self._ridge: RidgeState | None = None

    def reset(self, rng: np.random.Generator) -> None:
        self._rng, self._ridge = rng, None          # boyut ilk gözlemde (lazy) belirlenir

    def select(self, obs: Observation, k: int) -> IntArray:
        # TODO(Hafta 4): X = builder.build(obs); ridge lazy init; skor = Xθ + α·sqrt(diag(X A⁻¹ Xᵀ));
        #                top_k_indices ile k kol seç
        raise NotImplementedError

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        # TODO(Hafta 4): her seçilen kol için x'i yeniden kur; ÖNCE tüm slate için radius'ları tur başındaki
        #                ridge durumundan hesapla (Cheng 2025: M_{t-1}), SONRA w = weighter.weight(x, radius)
        #                ile ridge.update(x, r, w) uygula (sıralı güncelleme radius'u değiştirmesin)
        raise NotImplementedError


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
