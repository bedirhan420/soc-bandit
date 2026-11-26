"""Hafta 5 / E5: SNAP yükleyici ve arkadaş önerisi ortamı."""
import gzip
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from socbandit.bootstrap import load_plugins
from socbandit.config import load_config
from socbandit.core.registries import AGENTS
from socbandit.environment.friend_env import FriendOfFriendCandidates
from socbandit.experiments.compose import build_env
from socbandit.experiments.loop import SimulationLoop
from socbandit.networks.generators import SnapEgoFacebookLoader

load_plugins()


@pytest.fixture()
def snap_file(tmp_path):
    g = nx.powerlaw_cluster_graph(400, 8, 0.5, seed=3)
    g.add_edge(0, 0)                                            # öz-döngü atılmalı
    g.add_edge(1000, 1001)                                      # küçük bileşen atılmalı
    path = tmp_path / "facebook_combined.txt.gz"
    with gzip.open(path, "wt") as f:
        for u, v in g.edges():
            f.write(f"{u} {v}\n")
    return path


def _cfg(snap_file, tmp_path, n_users=120, rounds=6):
    yaml = tmp_path / "e5.yaml"
    base = (Path(__file__).parents[1] / "configs" / "base.yaml").resolve()
    yaml.write_text(f"""extends: {base}
name: e5_test
rounds_per_user: {rounds}
slate_size: 3
env:
  track: friend
  network: {{kind: snap_ego_facebook, n_users: {n_users}, params: {{path: {snap_file}}}}}
  behavior: {{acceptance_params: {{b0: -5.0, b_common: 0.5, b_sim: 4.0}}}}
metrics: [cumulative_reward, cumulative_regret, ctr]
agents:
  - {{name: common_neighbors}}
""")
    return load_config(yaml)


def test_loader_reads_gz_drops_selfloops_and_small_components_and_subsamples(snap_file):
    full = SnapEgoFacebookLoader(path=str(snap_file)).generate(np.random.default_rng(0))
    assert full.number_of_nodes() == 400 and nx.number_of_selfloops(full) == 0
    sub = SnapEgoFacebookLoader(n_users=100, path=str(snap_file)).generate(np.random.default_rng(1))
    assert sub.number_of_nodes() == 100 and nx.is_connected(sub)
    assert sorted(sub.nodes()) == list(range(100))
    again = SnapEgoFacebookLoader(n_users=100, path=str(snap_file)).generate(np.random.default_rng(1))
    assert nx.utils.graphs_equal(sub, again)                     # aynı tohum → aynı alt graf
    others = [SnapEgoFacebookLoader(n_users=100, path=str(snap_file)).generate(np.random.default_rng(s))
              for s in range(2, 6)]
    assert any(sorted(d for _, d in o.degree()) != sorted(d for _, d in sub.degree()) for o in others)


def test_loader_explains_how_to_get_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="snap.stanford.edu"):
        SnapEgoFacebookLoader(path=str(tmp_path / "yok.txt")).generate(np.random.default_rng(0))


def test_candidates_exclude_self_friends_and_accepted():
    g = nx.path_graph(6)                                         # 0-1-2-3-4-5
    gen = FriendOfFriendCandidates(max_candidates=10, min_candidates=2)
    c = gen.candidates(g, 2, excluded={4}, rng=np.random.default_rng(0))
    assert 2 not in c and 1 not in c and 3 not in c and 4 not in c
    assert int(c[0]) == 0                                        # arkadaşın arkadaşı (sıralı)
    assert len(c) >= 2                                           # eksik kısım arkadaş olmayanlarla tamamlanır


def test_friend_env_mechanics(snap_file, tmp_path):
    env = build_env(_cfg(snap_file, tmp_path), 0)
    env.reset()
    obs = env.next_observation()
    d = obs.state.n_topics
    assert obs.arm_vectors.shape == (obs.arm_ids.size, d + 2)
    assert obs.user_id not in obs.arm_ids and not set(obs.state.neighbors(obs.user_id)) & set(obs.arm_ids.tolist())
    with pytest.raises(ValueError):
        env.step(obs, np.array([obs.user_id, obs.arm_ids[0], obs.arm_ids[1]]))
    info = env.step(obs, obs.arm_ids[:3])
    assert info.expected_rewards.shape == (3,) and info.pseudo_regret >= 0.0
    assert obs.state.history(obs.user_id).shape == (d,)


def test_common_random_numbers_same_candidates_and_noise_across_agents(snap_file, tmp_path):
    cfg = _cfg(snap_file, tmp_path)
    seen = []
    for pick in (slice(0, 3), slice(-3, None)):
        env = build_env(cfg, 5)
        env.reset()
        rounds = []
        for _ in range(5):
            obs = env.next_observation()
            rounds.append((obs.user_id, tuple(obs.arm_ids)))
            env.step(obs, obs.arm_ids[pick])
        seen.append(rounds)
    # ilk tur aynı; kabul edilenler hariç tutulduğu için sonraki turlarda aday kümesi ajana bağlı olabilir
    assert seen[0][0] == seen[1][0]
    assert [u for u, _ in seen[0]] == [u for u, _ in seen[1]]   # gelen kullanıcı sırası ajandan bağımsız


def test_learning_agent_beats_random_on_toy_world(snap_file, tmp_path):
    from socbandit.core.registries import METRICS

    cfg = _cfg(snap_file, tmp_path, n_users=120, rounds=25)
    regret = {}
    for name, params in (("random", {}), ("linucb", {"alpha": 2.0}), ("hans_gate_linucb", {"alpha": 2.0})):
        env = build_env(cfg, 3)
        res = SimulationLoop(env, AGENTS.create(name, **params), [METRICS.create("cumulative_regret")]) \
            .run(np.random.default_rng(0))
        regret[name] = float(res.metrics["cum_regret"][-1])
    assert regret["linucb"] < regret["random"] and regret["hans_gate_linucb"] < regret["random"]


def test_user_already_friends_with_everyone_never_arrives(tmp_path):
    """SNAP'te BFS alt grafı çoğu zaman bir ego ağıdır: ego herkesle arkadaştır, ona önerilecek kimse yoktur."""
    g = nx.star_graph(60)                                        # 0 = ego, herkesle arkadaş
    g.add_edges_from((i, i + 1) for i in range(1, 60))           # yapraklar arasında da bağlar
    path = tmp_path / "ego.txt"
    nx.write_edgelist(g, path, data=False)
    env = build_env(_cfg(path, tmp_path, n_users=61, rounds=3), 0)
    env.reset()
    users = []
    while (obs := env.next_observation()) is not None:
        users.append(obs.user_id)
        env.step(obs, obs.arm_ids[:3])
    assert 0 not in users and len(users) > 0
    assert env.summary()["n_ineligible_users"] == 1.0
