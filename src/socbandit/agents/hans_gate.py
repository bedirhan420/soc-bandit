"""HANS-G: komşu bilgisini, tıklamaları daha iyi öngördüğü sürece kullanan HANS-LinUCB.

E2c teşhisi (docs/07): HANS'ın kazancı da zararı da kullanıcıların ilk birkaç tıklamasındaki komşu kullanımından
geliyor; komşu katsayısı β gerçek ilgiler açısından doğru olduğu hâlde σ = 0, orta homofilide pişmanlığı artırıyor.
Yani "komşular bilgilendirici mi?" sorusunun cevabı β'da değil, banditin kendi öngörü başarısında.

Kapı (gate): her turda, kullanıcının komşulu (z_N) ve komşusuz (z_self) bağlamı ayrı ayrı kurulur. Tıklama
gözlenince — model GÜNCELLENMEDEN önce (prequential) — paylaşılan θ ile iki bağlamın tıklama öngörüsünün karesel
hatası hesaplanır. Fark d = hata(komşulu) − hata(komşusuz), yalnızca komşu payı λ_u > `min_lambda` olan turlarda,
üstel ağırlıklı ortalamayla (yarı ömür `halflife` gözlem) izlenir. Kapı açık ⇔ ısınma bitmediyse (`warmup` gözlem)
ya da ortalama d < 0. Kapı kapalıyken temsil komşusuz öz-kestirimdir (λ = 0).

Tek bir kapı (kullanıcı başına değil): E2c'de karar bir dünyaya (homofili × gürültü) bağlıydı, kullanıcıya değil;
kullanıcı başına kapı erken tıklamalarda çok gürültülü olurdu.
"""
from __future__ import annotations

import numpy as np

from socbandit.agents.linear import LinUCBAgent
from socbandit.agents.utils import top_k_indices
from socbandit.core.interfaces import SampleWeighter
from socbandit.core.types import FloatArray, IntArray, Observation
from socbandit.features.context import InteractionContextBuilder
from socbandit.features.hans import HANSRepresentation


class GatedHANSAgent(LinUCBAgent):
    name = "hans_gate_linucb"

    def __init__(self, representation: HANSRepresentation, alpha: float = 1.0, ridge_lambda: float = 1.0,
                 weighter: SampleWeighter | None = None, warmup: int = 200, halflife: float = 2000.0,
                 min_lambda: float = 0.01) -> None:
        if not representation.use_neighbors:
            raise ValueError("Kapı, komşu kullanan bir HANS temsili ister")
        super().__init__(InteractionContextBuilder(representation), alpha, ridge_lambda, weighter)
        self.rep = representation
        self.warmup, self.min_lambda = warmup, min_lambda
        self.decay = 0.5 ** (1.0 / halflife)
        self._reset_gate()

    def _reset_gate(self) -> None:
        self._ew_sum = self._ew_weight = 0.0
        self._n_obs = 0
        self._open_calls = self._calls = 0
        self._alt: FloatArray | None = None        # seçilmeyen bağlamın özellik matrisi
        self._used_neighbors = False
        self._lam = 0.0

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        self._reset_gate()

    @property
    def gate_open(self) -> bool:
        if self._n_obs < self.warmup or self._ew_weight <= 0.0:
            return True
        return self._ew_sum / self._ew_weight < 0.0

    def _features(self, z: FloatArray, obs: Observation) -> FloatArray:
        f = np.einsum("i,aj->aij", z, obs.arm_vectors).reshape(obs.arm_vectors.shape[0], -1)
        return np.hstack([f, np.ones((f.shape[0], 1))])

    def select(self, obs: Observation, k: int) -> IntArray:
        z_nb, z_self, lam = self.rep.estimate_pair(obs.user_id, obs.state)
        open_ = self.gate_open
        x_nb, x_self = self._features(z_nb, obs), self._features(z_self, obs)
        features, self._alt = (x_nb, x_self) if open_ else (x_self, x_nb)
        self._used_neighbors, self._lam = open_, lam
        self._calls += 1
        self._open_calls += int(open_ and lam > self.min_lambda)
        self.rep._record(obs.user_id, obs.state, lam if open_ else 0.0)

        if self._ridge is None:
            from socbandit.agents.linear import RidgeState
            self._ridge = RidgeState(features.shape[1], self.ridge_lambda)
        ridge = self._ridge
        bonus = np.sqrt(np.maximum(((features @ ridge.a_inv) * features).sum(axis=1), 0.0))
        scores = features @ ridge.theta + self.alpha * bonus
        self._pending = (obs.round_idx, features)
        return obs.arm_ids[top_k_indices(scores, k, self._rng)]

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        if self._ridge is not None and self._pending is not None and self._alt is not None \
                and self._lam > self.min_lambda:
            used, alt = self._pending[1], self._alt
            x_nb, x_self = (used, alt) if self._used_neighbors else (alt, used)
            pos = {int(arm): i for i, arm in enumerate(obs.arm_ids)}
            idx = [pos[int(a)] for a in slate]
            theta = self._ridge.theta                          # güncellemeden ÖNCE: dürüst (prequential) öngörü
            err_nb = (x_nb[idx] @ theta - rewards) ** 2
            err_self = (x_self[idx] @ theta - rewards) ** 2
            for d in err_nb - err_self:
                self._ew_sum = self.decay * self._ew_sum + float(d)
                self._ew_weight = self.decay * self._ew_weight + 1.0
                self._n_obs += 1
        super().update(obs, slate, rewards)
        self._alt = None

    def diagnostics(self) -> dict[str, float]:
        out = super().diagnostics()
        out.update({
            "gate_open_final": float(self.gate_open),
            "gate_open_share": self._open_calls / self._calls if self._calls else float("nan"),
            "gate_mean_diff": self._ew_sum / self._ew_weight if self._ew_weight else float("nan"),
            "gate_n_obs": float(self._n_obs),
        })
        return out
