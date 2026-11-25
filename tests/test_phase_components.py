"""Faz diyagramı bileşenleri: Laplacian / yayılım düzgünleştiricileri ve blok birleştirmeli temsil."""
import networkx as nx
import numpy as np
import pytest

from socbandit.bootstrap import load_plugins
from socbandit.core.registries import AGENTS
from socbandit.environment.state import ObservedStateStore
from socbandit.features.representations import NeighborBlockRepresentation, SelfRepresentation
from socbandit.features.smoothers import LaplacianSmoother, NeighborMeanSmoother, PropagationSmoother

load_plugins()


def _state(graph=None, n_topics=3):
    graph = graph if graph is not None else nx.path_graph(4)
    n = graph.number_of_nodes()
    return ObservedStateStore(graph, np.full((n, n_topics), 1 / n_topics), np.zeros(n, dtype=bool))


def _click(state, user, topic, times=1):
    for _ in range(times):
        state.record(user, np.eye(state.n_topics)[[topic]], np.array([1.0]))


def test_state_exposes_user_count():
    assert _state().n_users == 4


# ───────────── Laplacian ─────────────
def test_laplacian_rows_are_probability_vectors():
    st = _state(nx.barabasi_albert_graph(30, 2, seed=1))
    for u in range(0, 30, 3):
        _click(st, u, u % 3, times=2)
    sm = LaplacianSmoother(gamma=2.0)
    for u in range(30):
        z = sm.smooth(u, st)
        assert z.min() >= 0 and z.sum() == pytest.approx(1.0)


def test_laplacian_gamma_zero_returns_own_history():
    st = _state()
    _click(st, 0, 0); _click(st, 3, 2)
    sm = LaplacianSmoother(gamma=0.0)
    assert np.allclose(sm.smooth(0, st), [1, 0, 0])
    assert np.allclose(sm.smooth(3, st), [0, 0, 1])


def test_laplacian_fills_unclicked_users_from_the_graph():
    # 0 - 1 - 2 : yalnız uçlar tıklamış; ortadaki kullanıcı iki ucun ortalamasını almalı
    st = _state(nx.path_graph(3))
    _click(st, 0, 0); _click(st, 2, 1)
    z_mid = LaplacianSmoother(gamma=1.0).smooth(1, st)
    assert z_mid[0] == pytest.approx(z_mid[1]) and z_mid[2] == pytest.approx(0.0, abs=1e-3)


def test_laplacian_reaches_two_hop_neighbors_unlike_neighbor_mean():
    st = _state(nx.path_graph(4))
    _click(st, 3, 2, times=3)                    # yalnız 3 tıklamış; 1, 3'e iki sıçrama uzak
    assert np.allclose(NeighborMeanSmoother().smooth(1, st), 1 / 3)      # doğrudan komşusu bilgi taşımıyor
    assert LaplacianSmoother(gamma=1.0).smooth(1, st)[2] > 0.9


def test_global_smoother_refreshes_on_schedule():
    st = _state()
    _click(st, 1, 0)
    sm = LaplacianSmoother(gamma=1.0, refresh_every=3)
    first = sm.smooth(0, st)
    _click(st, 1, 2, times=5)                    # durum değişti ama önbellek henüz yenilenmedi
    assert np.allclose(sm.smooth(0, st), first) and np.allclose(sm.smooth(0, st), first)
    assert not np.allclose(sm.smooth(0, st), first)        # 3 çağrı sonra yeniden hesaplandı


def test_global_smoother_recomputes_for_a_new_state():
    sm = LaplacianSmoother(gamma=1.0, refresh_every=1000)
    a, b = _state(), _state()
    _click(a, 1, 0); _click(b, 1, 2)
    assert np.argmax(sm.smooth(0, a)) == 0 and np.argmax(sm.smooth(0, b)) == 2


def test_smoother_output_cannot_corrupt_cache():
    st = _state(); _click(st, 1, 0)
    sm = LaplacianSmoother()
    z = sm.smooth(0, st); z[:] = -1
    assert sm.smooth(0, st).min() >= 0


# ───────────── yayılım ─────────────
def test_propagation_one_hop_without_restart_is_neighbor_average():
    st = _state(nx.path_graph(3))
    _click(st, 0, 0); _click(st, 2, 1)
    z = PropagationSmoother(alpha=0.0, hops=1).smooth(1, st)
    assert np.allclose(z, [0.5, 0.5, 0.0])


def test_propagation_keeps_isolated_users_and_validates():
    g = nx.path_graph(2); g.add_node(2)
    st = _state(g); _click(st, 2, 1)
    assert np.allclose(PropagationSmoother().smooth(2, st), [0, 1, 0])
    with pytest.raises(ValueError):
        PropagationSmoother(alpha=1.5)
    with pytest.raises(ValueError):
        PropagationSmoother(hops=0)


# ───────────── blok birleştirme ─────────────
def test_block_representation_concatenates_self_and_graph_blocks():
    st = _state()
    _click(st, 1, 0)
    rep = NeighborBlockRepresentation(SelfRepresentation(history_prior=5.0), NeighborMeanSmoother())
    z = rep.represent(0, st)
    assert rep.dim(3) == 6 and z.shape == (6,)
    assert np.allclose(z[:3], SelfRepresentation(5.0).represent(0, st))
    assert np.allclose(z[3:], [1, 0, 0])


@pytest.mark.parametrize("smoother", ["neighbor_mean", "laplacian", "propagation"])
def test_new_agents_are_registered_and_buildable(smoother):
    assert AGENTS.create("block_linucb", alpha=1.0, smoother=smoother) is not None
    assert AGENTS.create("net_linucb", alpha=1.0, neighbor_weight=0.5, smoother=smoother) is not None


# ───────────── karıştırılmış graf kontrolü ─────────────
def test_shuffled_control_preserves_degrees_but_changes_neighbors():
    from socbandit.features.smoothers import ShuffledNeighborMeanSmoother
    st = _state(nx.barabasi_albert_graph(60, 3, seed=2))
    sm = ShuffledNeighborMeanSmoother(seed=1)
    sm.smooth(0, st)
    assert [nb.size for nb in sm._neighbors] == [st.degree(u) for u in range(60)]
    changed = sum(set(sm._neighbors[u]) != set(st.neighbors(u)) for u in range(60))
    assert changed > 40


def test_shuffled_control_is_deterministic_per_seed():
    from socbandit.features.smoothers import ShuffledNeighborMeanSmoother
    st = _state(nx.barabasi_albert_graph(40, 2, seed=3))
    a, b = ShuffledNeighborMeanSmoother(seed=5), ShuffledNeighborMeanSmoother(seed=5)
    a.smooth(0, st); b.smooth(0, st)
    assert all(set(x) == set(y) for x, y in zip(a._neighbors, b._neighbors))
