"""Kullanıcı popülasyonu: graf + gizli gerçek (GroundTruth) + gözlenebilir profil."""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from socbandit.core.interfaces import BotBehavior
from socbandit.core.types import BoolArray, FloatArray


@dataclass(frozen=True)
class GroundTruth:
    """YALNIZCA ortam ve metrikler erişir; ajanlara ASLA verilmez (sızıntı yok)."""

    interests: FloatArray                      # (n, d) gizli ilgi
    is_bot: BoolArray                          # (n,)
    bot_behavior: BotBehavior | None = None


@dataclass(frozen=True)
class UserPopulation:
    graph: nx.Graph
    truth: GroundTruth
    profiles: FloatArray                       # (n, d) gözlenebilir profil
    cold_mask: BoolArray                       # (n,)
    meta: dict[str, float] = field(default_factory=dict)   # ölçülen homofili, ağ istatistikleri
