"""Bot yerleşim stratejileri: rastgele düğüm vs. yüksek merkezilikli (hub) düğüm."""
from __future__ import annotations

import networkx as nx
import numpy as np

from socbandit.core.interfaces import BotPlacement
from socbandit.core.registries import BOT_PLACEMENTS
from socbandit.core.types import IntArray


@BOT_PLACEMENTS.register("random")
class RandomPlacement(BotPlacement):
    def select(self, graph: nx.Graph, n_bots: int, rng: np.random.Generator) -> IntArray:
        return np.sort(rng.choice(graph.number_of_nodes(), size=n_bots, replace=False)).astype(np.int64)


@BOT_PLACEMENTS.register("hub")
class HubPlacement(BotPlacement):
    """Derece merkeziliği en yüksek n_bots düğüm (eşitlikte rng ile kır)."""

    def __init__(self, centrality: str = "degree") -> None:
        self.centrality = centrality

    def select(self, graph: nx.Graph, n_bots: int, rng: np.random.Generator) -> IntArray:
        # TODO(Hafta 4): derece (veya betweenness) hesapla; rng ile eşitlik kırarak ilk n_bots'u seç
        raise NotImplementedError
