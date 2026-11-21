from socbandit.core.interfaces import BanditAgent
from socbandit.core.registries import AGENTS, BOT_BEHAVIORS, BOT_PLACEMENTS, CLICK_MODELS, METRICS, NETWORKS, SMOOTHERS


def test_expected_components_registered():
    assert {"random", "popularity", "epsilon_greedy", "ucb1", "thompson",
            "linucb", "net_linucb", "logistic_ucb"} <= set(AGENTS.names())
    assert {"barabasi_albert", "watts_strogatz", "snap_ego_facebook"} <= set(NETWORKS.names())
    assert {"sigmoid", "linear"} <= set(CLICK_MODELS.names())
    assert {"random", "hub"} <= set(BOT_PLACEMENTS.names())
    assert {"untargeted_random", "targeted_promotion"} <= set(BOT_BEHAVIORS.names())
    assert {"identity", "neighbor_mean"} <= set(SMOOTHERS.names())
    assert {"cumulative_regret", "ctr", "exposure_diversity"} <= set(METRICS.names())


def test_every_agent_constructs_and_is_a_banditagent():
    for name in AGENTS.names():
        assert isinstance(AGENTS.create(name), BanditAgent), name
