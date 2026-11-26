"""HANS-G: komşu kapısı (agents/hans_gate.py)."""
import networkx as nx
import numpy as np
import pytest
from helpers import make_env

from socbandit.agents.hans_gate import GatedHANSAgent
from socbandit.bootstrap import load_plugins
from socbandit.core.registries import AGENTS
from socbandit.environment.state import ObservedStateStore
from socbandit.experiments.loop import SimulationLoop
from socbandit.features.hans import HANSRepresentation

load_plugins()


def test_gate_open_during_warmup_then_follows_sign_of_mean_difference():
    agent = GatedHANSAgent(HANSRepresentation(), warmup=10)
    assert agent.gate_open                                  # ısınma: açık
    agent._n_obs, agent._ew_weight = 10, 5.0
    agent._ew_sum = 0.3                                      # komşulu hata daha büyük → kapalı
    assert not agent.gate_open
    agent._ew_sum = -0.3                                     # komşulu hata daha küçük → açık
    assert agent.gate_open


def test_requires_neighbor_using_representation():
    with pytest.raises(ValueError):
        GatedHANSAgent(HANSRepresentation(use_neighbors=False))


def test_estimate_pair_matches_single_estimates():
    rng = np.random.default_rng(0)
    n, d = 40, 4
    st = ObservedStateStore(nx.cycle_graph(n), np.full((n, d), 1 / d), np.zeros(n, dtype=bool))
    for u in range(n):
        for t in rng.choice(d, size=6, p=[0.7, 0.1, 0.1, 0.1] if u < 20 else [0.1, 0.1, 0.1, 0.7]):
            st.record(u, np.eye(d)[[t]], np.array([1.0]))
    rep = HANSRepresentation(min_pool=5)
    z_nb, z_self, lam = rep.estimate_pair(3, st)
    z1, lam1 = rep._estimate(3, st)
    z2, _ = HANSRepresentation(min_pool=5, use_neighbors=False)._estimate(3, st)
    assert np.allclose(z_nb, z1) and lam == pytest.approx(lam1) and np.allclose(z_self, z2)


def test_closed_gate_selects_like_self_only_agent():
    """Kapı hep kapalıysa HANS-G, komşusuz HANS ile aynı kararları verir (aynı tohum)."""
    class AlwaysClosed(GatedHANSAgent):
        @property
        def gate_open(self):
            return False

    picks = []
    for make in (lambda: AlwaysClosed(HANSRepresentation(min_pool=5), alpha=4.0),
                 lambda: AGENTS.create("hans_linucb", alpha=4.0, min_pool=5, use_neighbors=False)):
        env, _ = make_env(n_users=40, rounds_per_user=8)
        agent = make()
        env.reset()
        agent.reset(np.random.default_rng(0))
        chosen = []
        while (obs := env.next_observation()) is not None:
            slate = agent.select(obs, env.slate_size)
            chosen.append(tuple(slate))
            agent.update(obs, slate, env.step(obs, slate).rewards)
        picks.append(chosen)
    assert picks[0] == picks[1]


def test_agent_runs_end_to_end_and_reports_gate_diagnostics():
    env, _ = make_env(n_users=40, rounds_per_user=10)
    agent = AGENTS.create("hans_gate_linucb", alpha=4.0, min_pool=5, warmup=50)
    SimulationLoop(env, agent, []).run(np.random.default_rng(1))
    diag = agent.diagnostics()
    assert {"gate_open_final", "gate_open_share", "gate_mean_diff", "gate_n_obs", "hans_lambda_mean"} <= set(diag)
    assert 0.0 <= diag["gate_open_share"] <= 1.0
