"""Ağ üreticileri (Strateji + Factory). Düğümler 0..n-1 ardışık tamsayıdır."""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np

from socbandit.core.interfaces import NetworkGenerator
from socbandit.core.registries import NETWORKS


def _nx_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


@NETWORKS.register("barabasi_albert")
class BarabasiAlbertGenerator(NetworkGenerator):
    def __init__(self, n_users: int, m: int = 3) -> None:
        self.n_users, self.m = n_users, m

    def generate(self, rng: np.random.Generator) -> nx.Graph:
        return nx.barabasi_albert_graph(self.n_users, self.m, seed=_nx_seed(rng))


@NETWORKS.register("watts_strogatz")
class WattsStrogatzGenerator(NetworkGenerator):
    def __init__(self, n_users: int, k: int = 6, p: float = 0.1) -> None:
        self.n_users, self.k, self.p = n_users, k, p

    def generate(self, rng: np.random.Generator) -> nx.Graph:
        return nx.connected_watts_strogatz_graph(self.n_users, self.k, self.p, seed=_nx_seed(rng))


@NETWORKS.register("snap_ego_facebook")
class SnapEgoFacebookLoader(NetworkGenerator):
    """SNAP `facebook_combined.txt` (4039 düğüm). Dosya `data/raw/` altına elle indirilir.

    n_users verilirse BFS tabanlı alt örnekleme yapılır (rng ile rastgele başlangıç düğümü).
    """

    def __init__(self, n_users: int | None = None, path: str = "data/raw/facebook_combined.txt") -> None:
        self.n_users, self.path = n_users, Path(path)

    def generate(self, rng: np.random.Generator) -> nx.Graph:
        # TODO(Hafta 2): 1) dosya yoksa anlaşılır hata ver  2) nx.read_edgelist(nodetype=int)
        # 3) n_users varsa BFS alt örnekleme (en büyük bağlı bileşen)  4) nx.convert_node_labels_to_integers
        raise NotImplementedError
