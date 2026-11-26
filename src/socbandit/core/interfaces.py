"""Soyut sözleşmeler (ABC). Üst katmanlar YALNIZCA bunlara bağımlıdır (DIP)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import networkx as nx
import numpy as np

from socbandit.core.types import FloatArray, IntArray, Observation, StepInfo


# ───────────────────────── Ortam tarafı ─────────────────────────
class ObservableState(ABC):
    """Ajanın okuyabildiği durum (ISP: yalnız okuma). Gizli ilgi vektörü burada YOKTUR."""

    @property
    @abstractmethod
    def n_topics(self) -> int: ...
    @property
    @abstractmethod
    def n_users(self) -> int:
        """Gözlenebilir kullanıcı sayısı (global graf düzgünleştiricileri için)."""
    @abstractmethod
    def profile(self, user_id: int) -> FloatArray:
        """Herkese açık (gürültülü / soğuk başlangıçta boş) profil vektörü, (d,)."""
    @abstractmethod
    def history(self, user_id: int) -> FloatArray:
        """Kullanıcının gözlenen tıklama histogramı (konu başına tıklama sayısı), (d,)."""
    def history_sq(self, user_id: int) -> float | None:
        """Σ_tıklama ||v||² (geçmişe eklenen vektörlerin kare normları toplamı); bilinmiyorsa None.

        HANS'ın 'empirical' gözlem varyansı kestirimi için. Tek-sıcak tıklamalarda tıklama sayısına eşittir.
        """
        return None

    @abstractmethod
    def n_interactions(self, user_id: int) -> int: ...
    @abstractmethod
    def neighbors(self, user_id: int) -> IntArray: ...
    @abstractmethod
    def degree(self, user_id: int) -> int: ...


class RecEnvironment(ABC):
    """Öneri ortamı. Sözleşme: reset -> (next_observation -> step)* -> None."""

    @property
    @abstractmethod
    def slate_size(self) -> int: ...
    @property
    @abstractmethod
    def horizon(self) -> int: ...
    @abstractmethod
    def reset(self) -> None: ...
    @abstractmethod
    def next_observation(self) -> Observation | None:
        """Sıradaki kullanıcı/aday kümesi; ufuk dolunca None."""
    @abstractmethod
    def step(self, obs: Observation, slate: IntArray) -> StepInfo: ...

    def summary(self) -> dict[str, float]:
        """Dünya özeti (ağ istatistikleri, ölçülen homofili...). Sonuç üst verisine yazılır."""
        return {}


class ClickModel(ABC):
    """P(tıklama | ilgi, içerik). Strateji: sigmoid / doğrusal (model sapması deneyi)."""

    @abstractmethod
    def prob(self, interest: FloatArray, item_vectors: FloatArray) -> FloatArray:
        """interest (d,), item_vectors (m, d) -> (m,) olasılık."""


class AcceptanceModel(ABC):
    """P(bağlantı kabulü | ortak komşu, ilgi benzerliği) — arkadaş önerisi izi."""

    @abstractmethod
    def prob(self, n_common_neighbors: IntArray, interest_similarity: FloatArray) -> FloatArray: ...


class NetworkGenerator(ABC):
    @abstractmethod
    def generate(self, rng: np.random.Generator) -> nx.Graph:
        """Düğümleri 0..n-1 ardışık tam sayı olan yönsüz graf döndürür."""


class BotBehavior(ABC):
    """Botun bir slate'e verdiği tepki (Strateji)."""

    @abstractmethod
    def react(self, slate: IntArray, uniforms: FloatArray) -> FloatArray:
        """uniforms: ortak rastgele sayı bandından (CRN) gelen U(0,1); çıktı (k,) 0/1."""

    def react_with(self, slate: IntArray, uniforms: FloatArray, genuine_probs: FloatArray) -> FloatArray:
        """Ortamın çağırdığı giriş noktası (varsayılan: `react`, eski davranışlar değişmez).

        genuine_probs: botun düğümündeki (homofilik) ilgi vektörüyle GERÇEK bir kullanıcının bu slate'e
        tıklama olasılıkları — kamuflajlı botlar bunu taklit eder.
        """
        return self.react(slate, uniforms)
    @property
    def target_items(self) -> IntArray:
        return np.empty(0, dtype=np.int64)


class BotPlacement(ABC):
    """Botların hangi düğümlere yerleşeceği (Strateji): rastgele / hub."""

    @abstractmethod
    def select(self, graph: nx.Graph, n_bots: int, rng: np.random.Generator) -> IntArray: ...


# ───────────────────────── Ajan tarafı ─────────────────────────
class BanditAgent(ABC):
    """Tüm algoritmaların ortak sözleşmesi (LSP: hepsi birbirinin yerine geçebilir)."""

    name: str = "agent"

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> None: ...
    @abstractmethod
    def select(self, obs: Observation, k: int) -> IntArray:
        """obs.arm_ids içinden k farklı kol id'si döndürür (slate)."""
    @abstractmethod
    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None: ...

    def diagnostics(self) -> dict[str, float]:
        """Koşu sonunda kaydedilecek iç durum özetleri (ör. HANS'ın ortalama λ'sı). Varsayılan: yok."""
        return {}


class UserRepresentation(ABC):
    """Ajanın kullanıcıyı nasıl temsil ettiği z_u (Strateji + Decorator tabanı)."""

    @abstractmethod
    def dim(self, n_topics: int) -> int: ...
    @abstractmethod
    def represent(self, user_id: int, state: ObservableState) -> FloatArray: ...


class GraphSmoother(ABC):
    """Komşuluk bilgisinden kullanıcı vektörü türetir (komşu ortalaması / Laplacian / yayılım)."""

    @abstractmethod
    def smooth(self, user_id: int, state: ObservableState) -> FloatArray: ...


class ContextBuilder(ABC):
    """(kullanıcı, kol) -> özellik matrisi. LinUCB'nin x_{t,a} vektörlerini üretir."""

    @abstractmethod
    def dim(self, n_topics: int, d_arm: int) -> int: ...
    @abstractmethod
    def build(self, obs: Observation) -> FloatArray:
        """(n_arms, dim) matris."""


class SampleWeighter(ABC):
    """Ridge güncellemesinde gözlem ağırlığı (savunma stratejisi; Null Object = Uniform)."""

    @abstractmethod
    def weight(self, context: FloatArray, radius: float) -> float:
        """radius = sqrt(x^T A^{-1} x) (güven yarıçapı)."""


# ───────────────────────── Ölçüm / gözlemci ─────────────────────────
class Metric(ABC):
    """Gözlemci (Observer): her turu dinler, sonunda sonuç üretir."""

    name: str = "metric"

    @abstractmethod
    def reset(self, horizon: int) -> None: ...
    @abstractmethod
    def on_step(self, info: StepInfo) -> None: ...
    @abstractmethod
    def result(self) -> dict[str, Any]:
        """Dizi / skaler içeren sözlük (ör. {'cum_regret': np.ndarray})."""
