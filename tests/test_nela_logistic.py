"""NELA (agents/nela.py), lojistik UCB (agents/linear.py) ve tespit isabeti (experiments/runner.py)."""
import numpy as np
import pytest

from socbandit.bootstrap import load_plugins
from socbandit.core.registries import AGENTS
from socbandit.experiments.loop import SimulationLoop
from socbandit.experiments.runner import detection_scores
from helpers import make_env

load_plugins()


def _drive(agent, env, n_rounds, reward_fn):
    env.reset()
    agent.reset(np.random.default_rng(1))
    rows = []
    for _ in range(n_rounds):
        obs = env.next_observation()
        slate = agent.select(obs, env.slate_size)
        pos = {int(a): j for j, a in enumerate(obs.arm_ids)}
        x = np.hstack([obs.arm_vectors, np.ones((len(obs.arm_ids), 1))])
        r = np.array([reward_fn(obs.user_id, x[pos[int(a)]]) for a in slate], dtype=float)
        env.step(obs, slate)                       # yalnız sıradaki kullanıcıya geçmek için (ödülü kullanılmaz)
        agent.update(obs, slate, r)
        rows += [(obs.user_id, x[pos[int(a)]], rr) for a, rr in zip(slate, r)]
    return rows


@pytest.mark.parametrize("name", ["nela", "logistic_ucb"])
def test_runs_end_to_end(name):
    env, _ = make_env(n_users=30, rounds_per_user=10)
    assert SimulationLoop(env, AGENTS.create(name), []).run(np.random.default_rng(0)) is not None


def test_update_before_select_raises():
    from socbandit.agents.nela import NELAAgent
    env, _ = make_env(n_users=10, rounds_per_user=2)
    env.reset()
    agent = NELAAgent()
    agent.reset(np.random.default_rng(0))
    obs = env.next_observation()
    with pytest.raises(RuntimeError):
        agent.update(obs, obs.arm_ids[:env.slate_size], np.zeros(env.slate_size))


def test_nela_theta_matches_direct_ridge_without_detection():
    """V = 0 iken Θ̂, z = W[:,u] ⊗ x tasarımıyla doğrudan kurulan ridge çözümüyle aynı olmalı."""
    from socbandit.agents.nela import NELAAgent
    env, _ = make_env(n_users=12, rounds_per_user=3)
    agent = NELAAgent(use_detection=False)
    rng = np.random.default_rng(3)
    rows = _drive(agent, env, 30, lambda u, x: float(rng.integers(0, 2)))
    n, d = agent._n, agent._d
    a, b = np.eye(n * d), np.zeros(n * d)
    for u, x, r in rows:
        z = np.kron(agent._w[:, u], x)
        a += np.outer(z, z)
        b += z * r
    assert np.allclose(agent._theta.ravel(), np.linalg.solve(a, b), atol=1e-8)


def test_nela_flags_planted_anomaly():
    """Bir kullanıcının ödülü güçlü bir artıkla kaydırılınca yalnız o (ya da en çok o) işaretlenmeli."""
    from socbandit.agents.nela import NELAAgent
    env, _ = make_env(n_users=15, rounds_per_user=60)
    agent = NELAAgent(lasso_scale=0.02, refresh_every=50)
    theta = np.zeros(6)
    theta[-1] = 0.2
    bad = 3
    shift = np.zeros(6)
    shift[0] = 3.0
    rng = np.random.default_rng(4)
    _drive(agent, env, 900, lambda u, x: float(x @ (theta + (shift if u == bad else 0))) + 0.01 * rng.normal())
    flagged = agent.flagged_users()
    assert bad in flagged
    assert len(flagged) <= 3


def test_logistic_recovers_direction():
    """Lojistik UCB, p = σ(wᵀx) ile üretilen tıklamalarda w'nin yönünü bulmalı."""
    from socbandit.agents.linear import LogisticUCBAgent

    class Identity:                                # bağlam = içerik vektörü
        def build(self, obs):
            return np.asarray(obs.arm_vectors, dtype=float)

    env, _ = make_env(n_users=20, rounds_per_user=40)
    env.reset()
    agent = LogisticUCBAgent(Identity(), alpha=0.5)
    agent.reset(np.random.default_rng(0))
    rng = np.random.default_rng(5)
    w = np.zeros(env.next_observation().arm_vectors.shape[1])
    w[0], w[1] = 4.0, -4.0
    env.reset()
    for _ in range(600):
        obs = env.next_observation()
        slate = agent.select(obs, env.slate_size)
        pos = {int(a): j for j, a in enumerate(obs.arm_ids)}
        p = 1 / (1 + np.exp(-(obs.arm_vectors[[pos[int(a)] for a in slate]] @ w)))
        env.step(obs, slate)
        agent.update(obs, slate, (rng.random(len(p)) < p).astype(float))
    est = agent.theta
    assert est[0] > est[1]
    assert np.corrcoef(est, w)[0, 1] > 0.5


def test_detection_scores():
    out = detection_scores([0, 1, 4], np.array([True, False, False, False, True]))
    assert out["det_true_pos"] == 2 and out["det_false_pos"] == 1
    assert out["det_precision"] == pytest.approx(2 / 3) and out["det_recall"] == pytest.approx(1.0)
    empty = detection_scores([], np.array([False, True]))
    assert np.isnan(empty["det_precision"]) and empty["det_recall"] == 0.0
