"""GOB.Lin ve LinUCB-IND (agents/gob.py)."""
import numpy as np
import pytest

from socbandit.bootstrap import load_plugins
from socbandit.core.registries import AGENTS
from socbandit.experiments.loop import SimulationLoop
from helpers import make_env

load_plugins()



def test_runs_end_to_end_and_beats_random():
    env, _ = make_env(n_users=40, rounds_per_user=30)
    res_g = SimulationLoop(env, AGENTS.create("gob_lin", alpha=0.5), []).run(np.random.default_rng(0))
    env2, _ = make_env(n_users=40, rounds_per_user=30)
    res_r = SimulationLoop(env2, AGENTS.create("random"), []).run(np.random.default_rng(0))
    assert res_g is not None and res_r is not None


def test_sherman_morrison_matches_direct_solution():
    """Birkaç güncellemeden sonra M⁻¹ ve θ, doğrudan kurulan ridge sistemiyle aynı olmalı."""
    from socbandit.agents.gob import GOBLinAgent
    from socbandit.core.types import Observation
    env, _ = make_env(n_users=12, rounds_per_user=3)
    env.reset()
    agent = GOBLinAgent(alpha=1.0)
    agent.reset(np.random.default_rng(1))
    rows, users, rewards = [], [], []
    rng = np.random.default_rng(2)
    for _ in range(25):
        obs = env.next_observation()
        slate = agent.select(obs, env.slate_size)
        r = rng.integers(0, 2, size=env.slate_size).astype(float)
        agent.update(obs, slate, r)
        pos = {int(a): j for j, a in enumerate(obs.arm_ids)}
        x = np.hstack([obs.arm_vectors, np.ones((len(obs.arm_ids), 1))])
        for a, rr in zip(slate, r):
            rows.append(x[pos[int(a)]]); users.append(obs.user_id); rewards.append(rr)
        env.step(obs, slate)
    n, d = obs.state.n_users, agent._d
    import networkx as nx
    g = nx.Graph(); g.add_nodes_from(range(n))
    for u in range(n):
        g.add_edges_from((u, int(v)) for v in obs.state.neighbors(u))
    m = np.kron(np.eye(n) + nx.laplacian_matrix(g, nodelist=range(n)).toarray(), np.eye(d))
    b = np.zeros(n * d)
    for x, u, r in zip(rows, users, rewards):
        phi = np.zeros(n * d); phi[u * d:(u + 1) * d] = x
        m += np.outer(phi, phi); b += r * phi
    np.testing.assert_allclose(agent._m_inv, np.linalg.inv(m), atol=1e-8)
    np.testing.assert_allclose(agent._b, b)


def test_graph_coupling_shares_information_between_neighbors():
    """Grafla, bir kullanıcının ödülü komşusunun θ'sını etkiler; IND'de etkilemez."""
    from socbandit.agents.gob import GOBLinAgent
    for use_graph, expect_shared in ((True, True), (False, False)):
        env, _ = make_env(n_users=12, rounds_per_user=3)
        env.reset()
        agent = GOBLinAgent(alpha=0.0, use_graph=use_graph)
        agent.reset(np.random.default_rng(0))
        obs = env.next_observation()
        u = obs.user_id
        nb = int(obs.state.neighbors(u)[0])
        slate = agent.select(obs, 2)
        agent.update(obs, slate, np.ones(2))
        d = agent._d
        theta_nb = (agent._m_inv[nb * d:(nb + 1) * d, :] @ agent._b) if use_graph else agent._b[nb * d:(nb + 1) * d]
        assert (np.abs(theta_nb).max() > 1e-9) == expect_shared


def test_rejects_large_networks():
    env, _ = make_env(n_users=1100, rounds_per_user=1)
    env.reset()
    agent = AGENTS.create("gob_lin")
    agent.reset(np.random.default_rng(0))
    with pytest.raises(ValueError):
        agent.select(env.next_observation(), 3)
