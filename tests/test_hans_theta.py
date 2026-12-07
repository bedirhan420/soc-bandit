"""HANS-θ: kullanıcı başına θ_i + uyarlamalı graf önseli (agents/hans_theta.py)."""
import numpy as np
import pytest

from socbandit.agents.hans_theta import HANSThetaAgent
from socbandit.bootstrap import load_plugins
from socbandit.core.registries import AGENTS
from socbandit.experiments.loop import SimulationLoop
from helpers import make_env

load_plugins()


def _run(agent, **env_kw):
    env, _ = make_env(**env_kw)
    SimulationLoop(env, agent, []).run(np.random.default_rng(0))
    return agent


def test_marginal_loglik_matches_direct_gaussian():
    """Yeterli istatistiklerle hesaplanan olabilirlik, y ~ N(Xm, σ²I + τ²XXᵀ) ile aynı olmalı."""
    rng = np.random.default_rng(0)
    ag = HANSThetaAgent()
    n_users, d = 3, 4
    ag._d, ag._n = d, n_users
    ag._G, ag._g = np.zeros((n_users, d, d)), np.zeros((n_users, d))
    ag._yy, ag._cnt = np.zeros(n_users), np.zeros(n_users, dtype=np.int64)
    data = []
    for i in range(n_users):
        X = rng.normal(size=(7, d)); y = rng.integers(0, 2, size=7).astype(float)
        ag._G[i], ag._g[i], ag._yy[i], ag._cnt[i] = X.T @ X, X.T @ y, y @ y, 7
        data.append((X, y))
    m = rng.normal(size=(n_users, d)); s2, t2 = 0.3, 0.05
    got = ag._loglik(np.arange(n_users), m, s2, (s2 / t2) * np.eye(d))
    want = 0.0
    for (X, y), mi in zip(data, m):
        cov = s2 * np.eye(len(y)) + t2 * X @ X.T
        r = y - X @ mi
        want += -0.5 * (np.linalg.slogdet(cov)[1] + r @ np.linalg.solve(cov, r))
    assert got == pytest.approx(want, rel=1e-9)   # ikisi de 2π sabitini içermez


def test_runs_end_to_end_with_diagnostics():
    ag = _run(AGENTS.create("hans_theta", alpha=0.1, min_pool=5), n_users=40, rounds_per_user=15)
    diag = ag.diagnostics()
    assert {"htheta_beta_mean", "htheta_sigma2", "htheta_tau2", "htheta_beta_pool"} <= set(diag)
    assert 0.0 <= diag["htheta_beta_pool"] <= 1.0


def test_none_mode_never_uses_neighbors():
    ag = _run(AGENTS.create("hier_lin", alpha=0.1, min_pool=5), n_users=40, rounds_per_user=15)
    assert ag.diagnostics()["htheta_beta_mean"] == 0.0


def test_fixed_mode_uses_given_beta():
    ag = _run(AGENTS.create("graph_lin", alpha=0.1, fixed_beta=0.3, min_pool=5), n_users=40, rounds_per_user=15)
    assert ag._stats["beta"] == pytest.approx(0.3)


def test_cold_user_prior_uses_profile_map():
    ag = _run(AGENTS.create("hier_lin", alpha=0.1, min_pool=5), n_users=40, rounds_per_user=15)
    i = 0
    m, prec, beta = ag._prior(i)
    expected = ag._stats["theta_pool"] + ag._stats["B"] @ ag._q[i]
    np.testing.assert_allclose(m, expected)
    assert np.all(np.linalg.eigvalsh(prec) > 0) and beta == 0.0


def test_profile_can_be_disabled():
    ag = _run(AGENTS.create("hans_theta", alpha=0.1, min_pool=5, use_profile=False), n_users=30, rounds_per_user=10)
    assert ag._q.shape[1] == 0 and ag._stats["B"].shape[1] == 0


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        HANSThetaAgent(neighbor_mode="sometimes")


def test_inv_degree_weighting_downweights_hubs():
    ag = HANSThetaAgent(neighbor_weighting="inv_degree")
    ag._deg = np.array([1.0, 1.0, 10.0])
    delta = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    m = ag._nb_mean(delta, np.array([1, 2]))
    np.testing.assert_allclose(m, [10 / 11, 1 / 11])          # derece 10'lu komşunun payı 1/11


def test_robust_weights_reduce_outlier_influence():
    ag = _run(AGENTS.create("hans_theta", alpha=0.1, min_pool=5, robust_nu=4.0), n_users=40, rounds_per_user=15)
    assert ag._w.max() <= (4.0 + ag._d) / 4.0 + 1e-9 and ag._w.min() >= 0.0


def test_new_options_validated():
    with pytest.raises(ValueError):
        HANSThetaAgent(robust_nu=0.0)
    with pytest.raises(ValueError):
        HANSThetaAgent(neighbor_weighting="pagerank")


def test_defaults_unchanged_from_e6():
    ag = HANSThetaAgent()
    assert ag.robust_nu is None and ag.neighbor_weighting == "uniform"


def test_mixture_option_runs_and_reports_components():
    ag = _run(AGENTS.create("hans_theta", alpha=0.1, min_pool=5, n_components=2), n_users=60, rounds_per_user=15)
    assert ag.diagnostics()["htheta_n_comp"] in (1.0, 2.0)
    m, prec, beta = ag._prior(0)
    assert m.shape == (ag._d,) and np.all(np.linalg.eigvalsh(prec) > 0)


def test_mixture_separates_two_distinct_groups():
    """İki belirgin kullanıcı grubu (zıt zevkler): karışım önseli iki bileşen seçmeli ve grupları ayırmalı."""
    rng = np.random.default_rng(0)
    ag = HANSThetaAgent(neighbor_mode="none", n_components=2, use_profile=False, min_pool=5)
    n, d = 80, 3
    ag._d, ag._n = d, n
    ag._G, ag._g = np.zeros((n, d, d)), np.zeros((n, d))
    ag._yy, ag._cnt = np.zeros(n), np.zeros(n, dtype=np.int64)
    ag._q = np.zeros((n, 0))
    ag._neighbors = [np.array([], dtype=np.int64) for _ in range(n)]
    ag._deg = np.ones(n)
    ag._stats = ag._default_stats()
    truth = np.where(np.arange(n)[:, None] < 40, np.array([0.6, 0.0, 0.1]), np.array([0.0, 0.6, 0.1]))
    for i in range(n):
        X = rng.dirichlet([0.3, 0.3, 0.3], size=60); X[:, 2] = 1.0
        y = (rng.random(60) < np.clip(X @ truth[i], 0, 1)).astype(float)
        ag._G[i], ag._g[i], ag._yy[i], ag._cnt[i] = X.T @ X, X.T @ y, y @ y, 60
    ag._refresh()
    assert ag._stats["n_comp"] == 2
    c = ag._stats["comp"]
    assert len(set(c[:40])) == 1 and len(set(c[40:])) == 1 and c[0] != c[-1]


def test_n_components_validated():
    with pytest.raises(ValueError):
        HANSThetaAgent(n_components=0)
