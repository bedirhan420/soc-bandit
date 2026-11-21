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
        n = graph.number_of_nodes()
        if n_bots > n:
            raise ValueError("n_bots düğüm sayısını aşamaz")
        if self.centrality == "degree":
            score = np.array([graph.degree(u) for u in range(n)], dtype=float)
        elif self.centrality == "betweenness":
            centrality = nx.betweenness_centrality(graph)
            score = np.array([centrality[u] for u in range(n)], dtype=float)
        else:
            raise ValueError(f"Bilinmeyen merkezilik: {self.centrality}")
        order = np.lexsort((rng.random(n), -score))      # önce skor (azalan), eşitlikte rastgele
        return np.sort(order[:n_bots]).astype(np.int64)
