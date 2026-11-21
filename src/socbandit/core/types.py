"""Katmanlar arası taşınan değişmez (immutable) veri tipleri."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # döngüsel import'u önlemek için
    from socbandit.core.interfaces import ObservableState

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Observation:
    """Ajanın bir turda GÖREBİLDİĞİ her şey. Gizli ilgi vektörü ve bot bilgisi YOKTUR.

    arm_ids      : aday kollar (içerik modunda içerik id, arkadaş modunda aday kullanıcı id)
    arm_vectors  : (n_arms, d_arm) kolların herkese açık özellikleri (konu vektörü vb.)
    state        : salt-okunur gözlenebilir durum (profil, tıklama geçmişi, komşular)
    """

    round_idx: int
    user_id: int
    arm_ids: IntArray
    arm_vectors: FloatArray
    state: ObservableState


@dataclass(frozen=True)
class StepInfo:
    """Bir turun SONUCU. Ajana yalnızca `rewards` iletilir; geri kalanı metrikler içindir."""

    round_idx: int
    user_id: int
    is_bot: bool
    is_cold_user: bool
    user_interaction_idx: int          # bu kullanıcının kaçıncı etkileşimi (0'dan)
    slate: IntArray                    # seçilen kol id'leri (k,)
    slate_vectors: FloatArray          # (k, d_arm) -> ILD için
    rewards: FloatArray                # (k,) gerçekleşen 0/1 (bot ise bot davranışı)
    expected_rewards: FloatArray       # (k,) gizli gerçek olasılıklar (yalnız gerçek kullanıcı)
    optimal_expected: float            # oracle top-k beklenen ödül toplamı
    target_hits: int = 0               # hedefli bot saldırısında öne çıkarılan içerik sayısı

    @property
    def pseudo_regret(self) -> float:
        """Beklenen (pseudo) pişmanlık; botların turunda 0 (bot gerçek tercih taşımaz)."""
        if self.is_bot:
            return 0.0
        return float(self.optimal_expected - self.expected_rewards.sum())
