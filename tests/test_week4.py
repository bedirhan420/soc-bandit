"""Hafta 4: temsil/bağlam, ridge, LinUCB, ağ destekli LinUCB, savunma ağırlığı, botlar."""
import networkx as nx
import numpy as np
import pytest

from helpers import LINEAR_E0, make_env
from socbandit.agents.linear import LinUCBAgent, RidgeState
from socbandit.agents.weighters import TrustRadiusWeighter, UniformWeighter
from socbandit.bots.behaviors import TargetedPromotionBot
from socbandit.bots.placement import HubPlacement, RandomPlacement
from socbandit.core.registries import AGENTS
from socbandit.core.seeding import SeedManager
from socbandit.environment.state import ObservedStateStore
from socbandit.experiments.loop import SimulationLoop
from socbandit.features.context import InteractionContextBuilder
from socbandit.features.representations import NeighborAugmentedRepresentation, SelfRepresentation
from socbandit.features.smoothers import NeighborMeanSmoother
from socbandit.metrics.collectors import CumulativeRegret, ExposureDiversity, TargetExposure


def _state(profile=None):
    """0-1-2-3 yol grafı, 3 konu; herkesin profili düzgün (ya da verilen)."""
    profiles = np.full((4, 3), 1 / 3)
    if profile is not None:
        profiles[0] = profile
    return ObservedStateStore(nx.path_graph(4), profiles, np.zeros(4, dtype=bool))


def _click(state, user, topic):
    state.record(user, np.eye(3)[[topic]], np.array([1.0]))


def _run(env, agent, extra=(), seed=1):
    out = SimulationLoop(env, agent, [CumulativeRegret(), *extra]).run(SeedManager(seed).generator("agent"))
    return out.metrics


# ───────────── temsil ve bağlam ─────────────
def test_self_representation_profile_then_history_mix():
    st = _state(profile=[0.7, 0.2, 0.1])
    rep = SelfRepresentation(history_prior=5.0)
    assert np.allclose(rep.represent(0, st), [0.7, 0.2, 0.1])            # tıklama yok -> profil
    _click(st, 0, 0)                                                      # 1 tıklama: μ = 1/6
    expected = 5 / 6 * np.array([0.7, 0.2, 0.1]) + 1 / 6 * np.array([1.0, 0.0, 0.0])
    assert np.allclose(rep.represent(0, st), expected) and rep.represent(0, st).sum() == pytest.approx(1.0)


def test_neighbor_mean_counts_one_vote_per_clicking_neighbor():
    st = _state()
    sm = NeighborMeanSmoother()
    assert np.allclose(sm.smooth(0, st), 1 / 3)                           # kimsenin tıklaması yok -> düzgün
    for _ in range(5):
        _click(st, 1, 0)                                                  # kullanıcı 1: 5 tıklama, konu 0
    _click(st, 3, 2)                                                      # kullanıcı 3: 1 tıklama, konu 2
    assert np.allclose(sm.smooth(0, st), [1, 0, 0])                       # tek komşu: 1
    assert np.allclose(sm.smooth(2, st), [0.5, 0, 0.5])                   # komşular 1 ve 3: eşit oy 


def test_neighbor_augmented_interpolates_and_validates():
    st = _state(profile=[0.6, 0.3, 0.1])
    _click(st, 1, 1)
    inner, smoother = SelfRepresentation(), NeighborMeanSmoother()
    z_in, z_sm = inner.represent(0, st), smoother.smooth(0, st)
    assert np.array_equal(NeighborAugmentedRepresentation(inner, smoother, 0.0).represent(0, st), z_in)
    assert np.allclose(NeighborAugmentedRepresentation(inner, smoother, 1.0).represent(0, st), z_sm)
    blended = NeighborAugmentedRepresentation(inner, smoother, 0.25).represent(0, st)
    assert np.allclose(blended, 0.75 * z_in + 0.25 * z_sm)
    with pytest.raises(ValueError):
        NeighborAugmentedRepresentation(inner, smoother, 1.5)


def test_context_builder_is_outer_product_with_bias():
    env, _ = make_env()
    env.reset()
    obs = env.next_observation()
    builder = InteractionContextBuilder(SelfRepresentation())
    x = builder.build(obs)
    d, d_arm = obs.state.n_topics, obs.arm_vectors.shape[1]
    assert x.shape == (obs.arm_ids.size, builder.dim(d, d_arm)) and np.all(x[:, -1] == 1.0)
    z = SelfRepresentation().represent(obs.user_id, obs.state)
    assert np.allclose(x[3, :-1], np.outer(z, obs.arm_vectors[3]).ravel())


# ───────────── ridge ─────────────
def test_ridge_sherman_morrison_matches_direct_solution():
    rng = np.random.default_rng(0)
    dim, lam = 6, 2.0
    ridge, a, b = RidgeState(dim, lam), lam * np.eye(dim), np.zeros(dim)
    for _ in range(200):
        x, r, w = rng.random(dim), float(rng.random() < 0.4), float(rng.uniform(0.2, 1.0))
        ridge.update(x, r, w)
        a, b = a + w * np.outer(x, x), b + w * r * x
    assert np.allclose(ridge.a_inv, np.linalg.inv(a), atol=1e-9)
    assert np.allclose(ridge.theta, np.linalg.solve(a, b), atol=1e-9)
    x = rng.random(dim)
    assert ridge.radius(x) == pytest.approx(float(np.sqrt(x @ np.linalg.inv(a) @ x)))


def test_trust_weighter_formula():
    w = TrustRadiusWeighter(c=1.0)
    assert w.weight(np.zeros(2), 0.5) == 1.0 and w.weight(np.zeros(2), 2.0) == pytest.approx(0.5)
    assert UniformWeighter().weight(np.zeros(2), 99.0) == 1.0


# ───────────── LinUCB davranışı ─────────────
@pytest.mark.sanity
def test_linucb_regret_is_sublinear_when_model_is_exactly_linear():
    """E0 + geçmiş karışımı kapalı (history_prior büyük) => x = u⊗v tam doğrusal => regret ≈ log t."""
    rates = []
    for seed in (1, 2, 3):
        env, _ = make_env(seed, n_users=100, rounds_per_user=40, overrides=LINEAR_E0)
        curve = _run(env, AGENTS.create("linucb", alpha=1.0, history_prior=1e9), seed=seed)["cum_regret"]
        q = len(curve) // 4
        rates.append((curve[q - 1], curve[-1] - curve[-q - 1]))
    first, last = np.mean([r[0] for r in rates]), np.mean([r[1] for r in rates])
    assert last < 0.2 * first                       # tur başı pişmanlık ilk çeyrekten son çeyreğe >5 kat düşer


@pytest.mark.sanity
def test_linucb_beats_random_and_ucb1_by_a_wide_margin():
    results = {}
    for name, params in (("random", {}), ("ucb1", {}), ("linucb", {"alpha": 1.0})):
        env, _ = make_env(n_users=100, rounds_per_user=40, overrides=LINEAR_E0)
        results[name] = _run(env, AGENTS.create(name, **params))["cum_regret"][-1]
    assert results["linucb"] < 0.15 * results["random"] and results["linucb"] < 0.15 * results["ucb1"]


@pytest.mark.sanity
def test_net_linucb_with_zero_weight_equals_linucb():
    curves = []
    for name, params in (("linucb", {"alpha": 0.3}), ("net_linucb", {"alpha": 0.3, "neighbor_weight": 0.0})):
        env, _ = make_env(n_users=60, rounds_per_user=15)
        curves.append(_run(env, AGENTS.create(name, **params))["cum_regret"])
    assert np.array_equal(curves[0], curves[1])


@pytest.mark.sanity
def test_features_are_built_once_per_round_and_never_after_the_reward():
    """update() bağlamı yeniden kurarsa ödül (state'e yazıldığı için) bağlama sızar."""
    calls = []

    class SpyBuilder(InteractionContextBuilder):
        def build(self, obs):
            calls.append(obs.round_idx)
            return super().build(obs)

    env, _ = make_env(n_users=30, rounds_per_user=5)
    agent = LinUCBAgent(SpyBuilder(SelfRepresentation()), alpha=0.5)
    _run(env, agent)
    assert calls == list(range(env.horizon))


def test_update_requires_select_of_same_round():
    env, _ = make_env()
    agent = AGENTS.create("linucb")
    agent.reset(np.random.default_rng(0))
    env.reset()
    obs = env.next_observation()
    with pytest.raises(RuntimeError):
        agent.update(obs, np.arange(5), np.zeros(5))


def test_large_trust_threshold_equals_uniform_weighting():
    curves = []
    for params in ({}, {"weighter": "trust_radius", "weighter_params": {"c": 1e9}}):
        env, _ = make_env(n_users=40, rounds_per_user=10)
        curves.append(_run(env, AGENTS.create("linucb", alpha=0.5, **params))["cum_regret"])
    assert np.array_equal(curves[0], curves[1])


def test_linucb_is_reproducible():
    curves = []
    for _ in range(2):
        env, _ = make_env(n_users=40, rounds_per_user=10)
        curves.append(_run(env, AGENTS.create("net_linucb", neighbor_weight=0.5), seed=3)["cum_regret"])
    assert np.array_equal(curves[0], curves[1])


# ───────────── botlar ─────────────
def test_hub_placement_selects_highest_degree_nodes():
    graph = nx.barabasi_albert_graph(200, 3, seed=0)
    chosen = HubPlacement().select(graph, 10, np.random.default_rng(0))
    rest = np.setdiff1d(np.arange(200), chosen)
    assert min(graph.degree(int(u)) for u in chosen) >= max(graph.degree(int(u)) for u in rest)


def test_hub_bots_touch_more_genuine_users_than_random_bots():
    graph = nx.barabasi_albert_graph(300, 3, seed=1)
    reach = []
    for placement in (HubPlacement(), RandomPlacement()):
        bots = set(int(b) for b in placement.select(graph, 30, np.random.default_rng(0)))
        reach.append(sum(1 for u in graph if u not in bots and bots & set(graph.neighbors(u))))
    assert reach[0] > 1.5 * reach[1]            # bot→komşu kirlenmesinin kapsamı (AS3 mekanizması)


def test_hub_placement_validation():
    graph = nx.path_graph(5)
    with pytest.raises(ValueError):
        HubPlacement().select(graph, 6, np.random.default_rng(0))
    with pytest.raises(ValueError):
        HubPlacement(centrality="pagerank").select(graph, 2, np.random.default_rng(0))
    assert len(HubPlacement(centrality="betweenness").select(graph, 2, np.random.default_rng(0))) == 2


def test_targeted_bot_clicks_targets_always_others_rarely():
    bot = TargetedPromotionBot(targets=[0], background_click_prob=0.02)
    out = bot.react(np.array([0, 1, 2]), np.array([0.9, 0.01, 0.9]))
    assert list(out) == [1.0, 1.0, 0.0]


@pytest.mark.sanity
def test_targeted_bots_inflate_target_exposure():
    shares = {}
    for ratio, behavior in ((0.0, "untargeted_random"), (0.3, "targeted_promotion")):
        values = []
        for seed in range(3):
            env, _ = make_env(seed, n_users=100, rounds_per_user=30, bot_ratio=ratio, bot_behavior=behavior)
            m = _run(env, AGENTS.create("ucb1"), [ExposureDiversity(50), TargetExposure()])
            share = m["exposure_counts"][0] / m["exposure_counts"].sum()
            if ratio > 0:
                assert m["target_exposure"] == pytest.approx(share)    # iki metrik tutarlı
            values.append(share)
        shares[ratio] = float(np.mean(values))
    assert shares[0.3] > 3 * shares[0.0]
