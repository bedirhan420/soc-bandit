"""HANS: kullanıcı başına uyarlanan komşu ağırlığı (features/hans.py)."""
import networkx as nx
import numpy as np
import pytest

from socbandit.bootstrap import load_plugins
from socbandit.core.registries import AGENTS
from socbandit.environment.state import ObservedStateStore
from socbandit.experiments.loop import SimulationLoop
from socbandit.features.hans import HANSRepresentation
from socbandit.features.smoothers import ShuffledNeighborMeanSmoother
from helpers import make_env

load_plugins()
D = 4


def _state(graph, profiles=None, cold=None):
    n = graph.number_of_nodes()
    profiles = profiles if profiles is not None else np.full((n, D), 1 / D)
    cold = cold if cold is not None else np.zeros(n, dtype=bool)
    return ObservedStateStore(graph, profiles, cold)


def _click(state, user, topic, times=1):
    for _ in range(times):
        state.record(user, np.eye(state.n_topics)[[topic]], np.array([1.0]))


def _homophilous_ring(n=40, agree=True, clicks=6, seed=0):
    """Halka: komşuların baskın konusu aynı (agree) ya da her kullanıcıda rastgele.

    Tıklamalar p_u = 0,7·e_konu + 0,1·(diğerleri) dağılımından örneklenir (σ² > 0 olsun diye).
    """
    rng = np.random.default_rng(seed)
    st = _state(nx.cycle_graph(n))
    for u in range(n):
        topic = (u // 10) % D if agree else int(rng.integers(D))
        p = np.full(D, 0.1)
        p[topic] = 0.7
        for t in rng.choice(D, size=clicks, p=p):
            _click(st, u, int(t))
    return st


def test_output_is_probability_vector_of_topic_dim():
    st = _homophilous_ring()
    rep = HANSRepresentation(min_pool=5)
    assert rep.dim(D) == D
    for u in range(0, 40, 7):
        z = rep.represent(u, st)
        assert z.shape == (D,) and z.min() >= -1e-12 and z.sum() == pytest.approx(1.0)


def test_user_without_data_leans_on_neighbors_and_data_rich_user_does_not():
    st = _homophilous_ring(clicks=6)
    st._history[0] = 0.0                                 # kullanıcı 0: hiç veri yok
    lam_empty = HANSRepresentation(min_pool=5).neighbor_weight(0, st)
    rng = np.random.default_rng(9)
    for t in rng.choice(D, size=300, p=[0.7, 0.1, 0.1, 0.1]):
        _click(st, 0, int(t))
    lam_rich = HANSRepresentation(min_pool=5).neighbor_weight(0, st)
    assert lam_empty > 0.5 > lam_rich


def test_lambda_is_larger_under_homophily_than_without():
    lam_h = np.mean([HANSRepresentation(min_pool=5).neighbor_weight(u, _homophilous_ring(agree=True))
                     for u in range(0, 40, 5)])
    lam_0 = np.mean([HANSRepresentation(min_pool=5).neighbor_weight(u, _homophilous_ring(agree=False))
                     for u in range(0, 40, 5)])
    assert lam_h > lam_0 + 0.1


def test_precise_profile_suppresses_neighbors():
    """Profil ile geçmiş tam uyuşuyorsa τ² küçük kalır ve komşu payı düşer (E2a'da σ=0 hücreleri)."""
    n = 40
    g = nx.cycle_graph(n)
    rng = np.random.default_rng(1)
    topics = rng.integers(D, size=n)                       # homofili yok: komşu bilgisi yanıltıcı
    profiles = np.eye(D)[topics] * 0.97 + 0.03 / D
    st_prof, st_none = _state(g, profiles), _state(g)
    for u in range(n):
        _click(st_prof, u, int(topics[u]), times=5)
        _click(st_none, u, int(topics[u]), times=5)
    lam_prof = HANSRepresentation(min_pool=5).neighbor_weight(0, st_prof)
    lam_none = HANSRepresentation(min_pool=5).neighbor_weight(0, st_none)
    assert lam_prof < lam_none


def test_sigma2_estimate_matches_multinomial_variance():
    rng = np.random.default_rng(3)
    p = np.array([0.4, 0.3, 0.2, 0.1])
    st = _state(nx.empty_graph(300))
    for u in range(300):
        for t in rng.choice(D, size=10, p=p):
            _click(st, u, int(t))
    rep = HANSRepresentation(use_neighbors=False)
    rep.represent(0, st)
    assert rep.diagnostics()["hans_sigma2"] == pytest.approx(1 - p @ p, abs=0.02)


def test_without_neighbors_lambda_is_zero_and_graph_is_ignored():
    st = _homophilous_ring()
    rep = HANSRepresentation(use_neighbors=False, min_pool=5)
    assert rep.neighbor_weight(3, st) == 0.0
    z = rep.represent(3, st)
    other = _state(nx.empty_graph(40))                    # aynı geçmişler, kenar yok
    other._history[:] = st._history
    assert np.allclose(z, HANSRepresentation(use_neighbors=False, min_pool=5).represent(3, other))


def test_isolated_user_gets_zero_lambda():
    g = nx.cycle_graph(30)
    g.add_node(30)
    st = _state(g)
    for u in range(30):
        _click(st, u, u % D, times=3)
    assert HANSRepresentation(min_pool=5).neighbor_weight(30, st) == 0.0


def test_lambda_max_caps_neighbor_share():
    st = _state(nx.cycle_graph(40))
    for u in range(1, 40):
        _click(st, u, 0, times=5)
    assert HANSRepresentation(min_pool=5, lambda_max=0.3).neighbor_weight(0, st) <= 0.3 + 1e-12


def test_shuffled_view_preserves_degrees_but_changes_neighbors():
    g = nx.barabasi_albert_graph(60, 2, seed=4)
    st = _state(g)
    view = ShuffledNeighborMeanSmoother(seed=1).view(st)
    assert [view.degree(u) for u in range(60)] == [st.degree(u) for u in range(60)]
    assert any(set(view.neighbors(u)) != set(st.neighbors(u)) for u in range(60))


def test_precision_weighting_limits_heavy_clickers():
    st = _state(nx.star_graph(3))                         # merkez 0; yapraklar 1, 2, 3
    _click(st, 1, 0, times=1000)                           # "bot" benzeri yoğun tıklayan
    _click(st, 2, 1, times=5)
    _click(st, 3, 1, times=5)
    rep = HANSRepresentation(neighbor_weighting="precision", min_pool=1)
    rep._prepare(st)
    nb = rep._neighbor_summary(0, st, rep._stats)
    assert nb.mean[1] > 0.5                                # bot tek oy, ağırlığı 1 ile sınırlı


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError):
        HANSRepresentation(neighbor_weighting="foo")
    with pytest.raises(ValueError):
        HANSRepresentation(lambda_max=1.5)


def test_agent_runs_end_to_end_and_reports_diagnostics():
    env, _ = make_env(n_users=40, rounds_per_user=10)
    agent = AGENTS.create("hans_linucb", alpha=4.0, min_pool=5)
    result = SimulationLoop(env, agent, []).run(np.random.default_rng(0))
    diag = agent.diagnostics()
    assert result is not None
    assert 0.0 <= diag["hans_lambda_mean"] <= 1.0
    assert {"hans_sigma2", "hans_tau2", "hans_cov", "hans_v0"} <= set(diag)


def test_plain_linucb_has_no_diagnostics():
    assert AGENTS.create("linucb").diagnostics() == {}


def test_self_source_uses_neighbor_profiles_without_clicks():
    """v2 ('self'): tıklamasız ama profilli komşular da bilgi taşır; v1 ('history') onları yok sayar."""
    n = 40
    g = nx.cycle_graph(n)
    profiles = np.full((n, D), 1 / D)
    profiles[1] = profiles[n - 1] = np.array([0.85, 0.05, 0.05, 0.05])
    st = _state(g, profiles)
    st._history[2:n - 1] = 0.0
    rng = np.random.default_rng(5)
    for u in range(2, n - 1):                              # havuz için yeterli veri (0'ın komşuları hariç)
        for t in rng.choice(D, size=6, p=[0.4, 0.2, 0.2, 0.2]):
            _click(st, u, int(t))
    hist_nb = HANSRepresentation(min_pool=5)
    self_nb = HANSRepresentation(min_pool=5, neighbor_source="self")
    hist_nb._prepare(st)
    self_nb._prepare(st)
    assert hist_nb._neighbor_summary(0, st, hist_nb._stats).voters == 0
    nb = self_nb._neighbor_summary(0, st, self_nb._stats)
    assert nb.voters == 2 and nb.mean[0] > 0.4
    with pytest.raises(ValueError):
        HANSRepresentation(neighbor_source="foo")


# --- obs_variance: 'multinomial' (v1, varsayılan) ve 'empirical' (Hafta 5c, arkadaş izi) ------------------------

def test_history_sq_sums_squared_norms_of_clicked_items():
    st = _state(nx.path_graph(3))
    slate = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0.25, 0.25, 0.25, 0.25]])
    st.record(0, slate, np.array([1.0, 1.0, 0.0]))     # tıklanan: 1. (||·||²=1) ve 2. (0,5)
    st.record(0, slate, np.array([0.0, 0.0, 1.0]))     # tıklanan: 3. (0,25)
    assert st.history_sq(0) == pytest.approx(1.75)
    assert st.history_sq(1) == 0.0


def test_empirical_equals_multinomial_for_one_hot_clicks():
    st = _homophilous_ring(agree=True, clicks=6)
    a = HANSRepresentation(obs_variance="multinomial", min_pool=5)
    b = HANSRepresentation(obs_variance="empirical", min_pool=5)
    for u in range(0, 40, 7):
        np.testing.assert_allclose(a.represent(u, st), b.represent(u, st))
        assert a.neighbor_weight(u, st) == pytest.approx(b.neighbor_weight(u, st))
    assert a.diagnostics()["hans_sigma2"] == pytest.approx(b.diagnostics()["hans_sigma2"])


def test_empirical_variance_is_zero_for_identical_mixture_observations():
    """Hep aynı karışım vektörünü gözleyen kullanıcı: gerçek yayılım 0; 'multinomial' bunu > 0 sanar."""
    st = _state(nx.cycle_graph(30))
    x = np.array([[0.4, 0.3, 0.2, 0.1]])
    for u in range(30):
        for _ in range(5):
            st.record(u, x, np.array([1.0]))
    rep_m = HANSRepresentation(obs_variance="multinomial", min_pool=5)
    rep_e = HANSRepresentation(obs_variance="empirical", min_pool=5)
    s_m = rep_m._per_obs_variance(st, 0, x[0], 5.0)
    s_e = rep_e._per_obs_variance(st, 0, x[0], 5.0)
    assert s_e == pytest.approx(0.0, abs=1e-12)
    assert s_m == pytest.approx((5 - 5 * float(x[0] @ x[0])) / 4)


def test_empirical_variance_is_unbiased_for_random_mixtures():
    rng = np.random.default_rng(3)
    p = np.array([0.5, 0.2, 0.2, 0.1])
    xs = rng.dirichlet(p * 2.0, size=(4000, 6))       # 4000 kullanıcı × 6 gözlem
    true = float(np.mean(np.sum((xs - xs.mean(axis=(0, 1))) ** 2, axis=2)))
    rep = HANSRepresentation(obs_variance="empirical")
    est = []
    for obs in xs[:2000]:
        st = _state(nx.empty_graph(1))
        for x in obs:
            st.record(0, x[None, :], np.array([1.0]))
        h = np.asarray(st.history(0))
        n = float(h.sum())
        est.append(rep._per_obs_variance(st, 0, h / n, n))
    # Kullanıcı içi yayılım: her kullanıcı aynı p'den çektiği için toplam yayılıma eşit olmalı.
    assert np.mean(est) == pytest.approx(true, rel=0.05)


def test_obs_variance_rejects_unknown_value():
    with pytest.raises(ValueError):
        HANSRepresentation(obs_variance="poisson")


def test_empirical_falls_back_when_state_has_no_history_sq():
    class _NoSq:
        def __init__(self, inner): self._i = inner
        def history_sq(self, u): return None
        def __getattr__(self, k): return getattr(self._i, k)
    st = _homophilous_ring(agree=True, clicks=6)
    rep = HANSRepresentation(obs_variance="empirical")
    h = np.asarray(st.history(0))
    n = float(h.sum())
    assert rep._per_obs_variance(_NoSq(st), 0, h / n, n) == pytest.approx(
        HANSRepresentation()._per_obs_variance(st, 0, h / n, n))


def test_factories_forward_obs_variance():
    for name in ("hans_linucb", "hans_gate_linucb"):
        agent = AGENTS.create(name, alpha=4.0, obs_variance="empirical")
        assert agent.builder.representation.obs_variance == "empirical"
    assert AGENTS.create("hans_linucb", alpha=4.0).builder.representation.obs_variance == "multinomial"
