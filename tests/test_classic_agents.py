"""Hafta 3: klasik ajanların doğruluk ve sözleşme testleri."""
import numpy as np
import pytest

from helpers import BernoulliBanditEnv, make_env
from socbandit.core.registries import AGENTS
from socbandit.core.seeding import SeedManager
from socbandit.experiments.loop import SimulationLoop
from socbandit.metrics.collectors import CumulativeRegret

PROBS = np.linspace(0.1, 0.6, 10)
HORIZON = 6000


def _regret(agent, seed=1):
    env = BernoulliBanditEnv(PROBS, HORIZON)
    result = SimulationLoop(env, agent, [CumulativeRegret()]).run(SeedManager(seed).generator("agent"))
    return result.metrics["cum_regret"]


def _mean_final(name, seeds=range(3), **params):
    return float(np.mean([_regret(AGENTS.create(name, **params), s)[-1] for s in seeds]))


@pytest.mark.sanity
def test_random_regret_is_linear():
    curve = _regret(AGENTS.create("random"))
    assert 0.45 < curve[HORIZON // 2 - 1] / curve[-1] < 0.55


@pytest.mark.sanity
def test_ucb1_regret_is_sublinear_and_beats_random():
    curve = _regret(AGENTS.create("ucb1"))
    assert curve[-1] < 0.5 * _regret(AGENTS.create("random"))[-1]
    assert curve[-1] / curve[HORIZON // 2 - 1] < 1.6     # doğrusal olsaydı ≈ 2


@pytest.mark.sanity
def test_thompson_and_epsilon_greedy_beat_random():
    random_final = _mean_final("random")
    assert _mean_final("thompson") < 0.5 * random_final
    assert _mean_final("epsilon_greedy", epsilon=0.05) < 0.5 * random_final


@pytest.mark.sanity
def test_popularity_locks_in_to_first_clicked_arm():
    """Saf tıklama sayısı = zengin daha zengin olur: keşif yok, ilk tıklanan kola kilitlenir.

    Bu özellik kasıtlıdır (AS4: çeşitlilik düşer; AS3: hedefli bot saldırısına açık).
    """
    for seed in range(3):
        agent = AGENTS.create("popularity")
        env = BernoulliBanditEnv(PROBS, 2000)
        SimulationLoop(env, agent, [CumulativeRegret()]).run(SeedManager(seed).generator("agent"))
        assert agent.pulls.max() / agent.pulls.sum() > 0.9


def test_all_non_contextual_agents_run_on_real_env_with_valid_slates():
    for name in ("random", "popularity", "epsilon_greedy", "ucb1", "thompson"):
        env, _ = make_env(n_users=30, rounds_per_user=10)
        result = SimulationLoop(env, AGENTS.create(name), [CumulativeRegret()]).run(
            SeedManager(0).generator("agent"))       # env.step geçersiz slate'te ValueError fırlatır
        assert result.metrics["cum_regret"].shape == (env.horizon,), name


def test_same_seed_same_agent_is_reproducible():
    a = _regret(AGENTS.create("thompson"), seed=4)
    b = _regret(AGENTS.create("thompson"), seed=4)
    assert np.array_equal(a, b)


def test_epsilon_validation():
    with pytest.raises(ValueError):
        AGENTS.create("epsilon_greedy", epsilon=1.5)


def test_epsilon_zero_is_pure_greedy_after_first_pulls():
    agent = AGENTS.create("epsilon_greedy", epsilon=0.0)
    env = BernoulliBanditEnv(PROBS, 2000)
    SimulationLoop(env, agent, [CumulativeRegret()]).run(SeedManager(2).generator("agent"))
    assert agent.pulls.argmax() == agent.successes.argmax()
