"""Hafta 2 doğruluk testleri: oracle, rastgele ajan, sızıntı, CRN, botlar, sözleşme ihlalleri."""
import numpy as np
import pytest

from helpers import OracleAgent, make_env
from socbandit.agents.baselines import RandomAgent
from socbandit.core.seeding import SeedManager
from socbandit.core.types import Observation
from socbandit.experiments.loop import SimulationLoop
from socbandit.metrics.collectors import CumulativeRegret
from socbandit.users.population import GroundTruth

pytestmark = pytest.mark.sanity


def _run(env, agent, seed=1):
    return SimulationLoop(env, agent, [CumulativeRegret()]).run(SeedManager(seed).generator("agent"))


def test_oracle_has_zero_regret():
    env, _ = make_env()
    curve = _run(env, OracleAgent(env)).metrics["cum_regret"]
    assert curve.shape == (env.horizon,) and abs(curve[-1]) < 1e-9


def test_random_regret_is_positive_and_roughly_linear():
    env, _ = make_env(n_users=100, rounds_per_user=40)
    curve = _run(env, RandomAgent()).metrics["cum_regret"]
    assert curve[-1] > 0
    half = curve[len(curve) // 2 - 1] / curve[-1]
    assert 0.4 < half < 0.6


def test_agent_cannot_reach_ground_truth():
    env, _ = make_env()
    env.reset()
    obs = env.next_observation()
    truth = env._pop.truth
    assert isinstance(obs, Observation)
    for value in vars(obs.state).values():
        assert not isinstance(value, GroundTruth)
        if isinstance(value, np.ndarray) and value.shape == truth.interests.shape:
            assert value is not truth.interests and not np.allclose(value, truth.interests)
    for name in ("interests", "truth", "is_bot", "_pop"):
        assert not hasattr(obs.state, name)


def test_same_seed_same_world_different_seed_different_world():
    (a, ba), (b, bb), (c, _) = make_env(3), make_env(3), make_env(4)
    pa, pb = ba.build_population(), bb.build_population()
    assert sorted(pa.graph.edges()) == sorted(pb.graph.edges())
    assert np.allclose(pa.truth.interests, pb.truth.interests)
    assert np.array_equal(a._arrivals, b._arrivals) and not np.array_equal(a._arrivals, c._arrivals)
    assert np.allclose(a._noise._u, b._noise._u)


def test_crn_different_agents_see_same_users_and_same_noise_per_item():
    env, _ = make_env(5)
    seen = []
    for agent in (RandomAgent(), OracleAgent(env)):
        env.reset()
        agent.reset(np.random.default_rng(0))
        users = []
        while (obs := env.next_observation()) is not None:
            users.append(obs.user_id)
            env.step(obs, agent.select(obs, env.slate_size))
        seen.append(users)
    assert seen[0] == seen[1]
    ids = np.array([3, 7])
    assert np.allclose(env._noise.uniforms(10, ids), env._noise.uniforms(10, ids))


def test_bot_ratio_zero_leaves_population_unchanged():
    _, b = make_env(2, bot_ratio=0.0)
    assert not b.build_population().truth.is_bot.any()


def test_bots_do_not_count_as_regret_and_arrive_at_ratio():
    env, _ = make_env(6, n_users=100, rounds_per_user=30, bot_ratio=0.2)
    assert env._pop.truth.is_bot.sum() == 20
    env.reset()
    infos = []
    agent = RandomAgent()
    agent.reset(np.random.default_rng(0))
    while (obs := env.next_observation()) is not None:
        infos.append(env.step(obs, agent.select(obs, env.slate_size)))
    bots = [i for i in infos if i.is_bot]
    assert 0.1 < len(bots) / len(infos) < 0.3
    assert all(i.pseudo_regret == 0.0 for i in bots)


def test_invalid_slates_are_rejected():
    env, _ = make_env()
    env.reset()
    obs = env.next_observation()
    with pytest.raises(ValueError):
        env.step(obs, np.array([1, 1, 2, 3, 4]))
    with pytest.raises(ValueError):
        env.step(obs, np.array([1, 2, 3]))


def test_next_observation_requires_reset():
    env, _ = make_env()
    with pytest.raises(RuntimeError):
        env.next_observation()


def test_cold_users_have_uniform_profile_and_history_grows():
    env, _ = make_env(7, cold=0.3)
    pop = env._pop
    assert pop.cold_mask.sum() == 18
    d = pop.profiles.shape[1]
    assert np.allclose(pop.profiles[pop.cold_mask], 1.0 / d)
    assert np.allclose(pop.profiles.sum(axis=1), 1.0)
    env.reset()
    obs = env.next_observation()
    before = obs.state.history(obs.user_id).sum()
    env.step(obs, env.oracle_slate(obs.user_id))
    assert obs.state.n_interactions(obs.user_id) == 1 and obs.state.history(obs.user_id).sum() >= before


def test_observable_state_is_read_only():
    env, _ = make_env()
    env.reset()
    obs = env.next_observation()
    for view in (obs.state.history(obs.user_id), obs.state.profile(obs.user_id)):
        with pytest.raises(ValueError):
            view[0] = 123.0
