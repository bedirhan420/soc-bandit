import networkx as nx
import numpy as np

from socbandit.users.interests import HomophilousInterestAssigner, measure_homophily


def _gap(h: float) -> float:
    rng = np.random.default_rng(0)
    g = nx.barabasi_albert_graph(300, 3, seed=1)
    x = HomophilousInterestAssigner(5, h, steps=3, concentration=0.5).assign(g, rng)
    assert np.allclose(x.sum(axis=1), 1.0)
    return measure_homophily(g, x, np.random.default_rng(1))["gap"]


def test_homophily_increases_neighbor_similarity():
    assert _gap(0.9) > _gap(0.0) + 0.05
