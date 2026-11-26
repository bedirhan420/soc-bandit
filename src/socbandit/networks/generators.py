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


_SNAP_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
_SNAP_CANDIDATES = ("data/snap/facebook_combined.txt.gz", "data/snap/facebook_combined.txt",
                    "data/raw/facebook_combined.txt.gz", "data/raw/facebook_combined.txt")


@NETWORKS.register("snap_ego_facebook")
class SnapEgoFacebookLoader(NetworkGenerator):
    """SNAP ego-Facebook (`facebook_combined.txt[.gz]`, 4039 düğüm, 88234 kenar). Dosya elle indirilir.

    n_users verilirse BFS alt örnekleme: en büyük bağlı bileşende rng ile seçilen bir düğümden başlayıp
    BFS sırasıyla ilk n_users düğümün ürettiği alt graf (bağlı kalır, yerel yoğunluk korunur). Her tohum farklı bir
    alt graf verir. Düğümler 0..n-1'e yeniden etiketlenir. Gerçek kullanıcı ilgisi YOKTUR: SNAP yalnız yapı sağlar.
    """

    def __init__(self, n_users: int | None = None, path: str | None = None) -> None:
        self.n_users = n_users
        self.path = Path(path) if path else None

    def _resolve(self) -> Path:
        options = [self.path] if self.path else [Path(c) for c in _SNAP_CANDIDATES]
        for option in options:
            if option is not None and option.exists():
                return option
        raise FileNotFoundError(
            "SNAP ego-Facebook dosyası bulunamadı (aranan: " + ", ".join(str(o) for o in options) + "). "
            f"İndirin: {_SNAP_URL} → proje kökünde data/snap/ altına koyun (sıkıştırılmış hâliyle olabilir).")

    def generate(self, rng: np.random.Generator) -> nx.Graph:
        graph = nx.read_edgelist(self._resolve(), nodetype=int)
        graph.remove_edges_from(nx.selfloop_edges(graph))
        component = max(nx.connected_components(graph), key=len)
        graph = graph.subgraph(component).copy()
        if self.n_users is not None and self.n_users < graph.number_of_nodes():
            nodes = sorted(graph.nodes())
            start = nodes[int(rng.integers(len(nodes)))]
            keep = [start, *(v for _, v in nx.bfs_edges(graph, start))][: self.n_users]
            graph = graph.subgraph(keep).copy()
        return nx.convert_node_labels_to_integers(graph, ordering="sorted")
