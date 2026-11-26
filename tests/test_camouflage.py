"""Hafta 5: kamuflajlı bot ve saldırı analizi."""
import numpy as np
import pandas as pd
import pytest

from socbandit.analysis.summary import bot_attack_table, bot_contrast_table, bot_degradation_table
from socbandit.bootstrap import load_plugins
from socbandit.bots.behaviors import TargetedPromotionBot
from socbandit.core.registries import BOT_BEHAVIORS

load_plugins()


def test_camouflage_clicks_targets_and_mimics_genuine_user_elsewhere():
    bot = BOT_BEHAVIORS.create("camouflage", targets=[7], target_click_prob=1.0)
    slate = np.array([7, 1, 2])
    genuine = np.array([0.05, 0.9, 0.1])
    clicks = bot.react_with(slate, np.array([0.99, 0.5, 0.5]), genuine)
    assert clicks.tolist() == [1.0, 1.0, 0.0]                # hedef her zaman; diğerleri gerçek olasılıkla
    rng = np.random.default_rng(0)
    rate = np.mean([bot.react_with(slate, rng.random(3), genuine)[1] for _ in range(4000)])
    assert rate == pytest.approx(0.9, abs=0.02)
    with pytest.raises(RuntimeError):
        bot.react(slate, np.zeros(3))


def test_old_behaviors_ignore_genuine_probs():
    bot = TargetedPromotionBot(targets=[3])
    u = np.array([0.5, 0.01, 0.9])
    assert np.array_equal(bot.react_with(np.array([3, 1, 2]), u, np.ones(3)), bot.react(np.array([3, 1, 2]), u))


def test_environment_feeds_camouflage_bot_with_its_own_interest_probabilities():
    from socbandit.config import load_config, set_by_path
    from socbandit.experiments.compose import build_env

    cfg = load_config("configs/e3b_camouflage_pilot.yaml")
    set_by_path(cfg.env, "bots.ratio", 0.2)
    set_by_path(cfg.env, "bots.behavior", "camouflage")
    set_by_path(cfg.env, "network.n_users", 60)
    cfg.rounds_per_user = 5
    env = build_env(cfg, 0)
    env.reset()
    bot_clicks, bot_non_target = 0.0, 0
    while (obs := env.next_observation()) is not None:
        slate = np.arange(1, env.slate_size + 1)               # hedef (0) hiç gösterilmez
        info = env.step(obs, slate)
        if info.is_bot:
            bot_clicks += info.rewards.sum()
            bot_non_target += slate.size
    assert bot_non_target > 0 and 0.0 < bot_clicks / bot_non_target < 0.9   # rastgele/tam tıklama değil


def _frame():
    rows = []
    rng = np.random.default_rng(1)
    for seed in range(10):
        for h in (0.5, 0.9):
            for ratio in (0.0, 0.1):
                for placement in ("random", "hub"):
                    for agent, harm in (("ref", 0.05), ("net", 0.25)):
                        extra = harm * ratio * 10 * (2 if placement == "hub" and agent == "net" else 1)
                        rows.append({"condition": f"h{h}-r{ratio}-{placement}", "seed": seed, "agent": agent,
                                     "cond_users.homophily": h, "cond_bots.ratio": ratio,
                                     "cond_bots.placement": placement,
                                     "regret_rate": (1 + h) * (1 + extra) + rng.normal(0, 0.005),
                                     "target_exposure": 0.02 + 0.1 * ratio})
    return pd.DataFrame(rows)


def test_attack_table_matches_clean_run_on_non_bot_dimensions():
    out = bot_attack_table(_frame(), "ref").set_index(["agent", "cond_users.homophily", "cond_bots.placement"])
    # ref: %5·1 = 0,05 bozulma her homofilide (h'ye göre ölçek farkı eşleştirmeyle yok olmalı)
    assert out.loc[("ref", 0.9, "random"), "degradation"] == pytest.approx(0.05, abs=0.01)
    assert out.loc[("net", 0.5, "hub"), "degradation"] == pytest.approx(0.5, abs=0.01)
    assert out.loc[("net", 0.5, "hub"), "diff_vs_ref"] > 0.4
    assert out.loc[("ref", 0.5, "hub"), "target_lift"] == pytest.approx(0.01)


def test_contrast_table_pairs_levels_within_agent():
    out = bot_contrast_table(_frame(), "placement", "hub", "random").set_index(["agent", "cond_users.homophily"])
    assert out.loc[("net", 0.5), "diff"] == pytest.approx(0.25, abs=0.01)
    assert abs(out.loc[("ref", 0.5), "diff"]) < 0.01
    assert out.loc[("net", 0.5), "p_holm"] < 0.05


def test_legacy_degradation_table_works_with_extra_condition_dimensions():
    """Regresyon: E3b'de homofili ızgarası varken eski tablo (agent, seed) anahtarıyla çöküyordu."""
    out = bot_degradation_table(_frame())
    ref = out[(out["agent"] == "ref")]
    assert len(out) == 10 * 2 * 2 * 2 and ref["degradation"].mean() == pytest.approx(0.05, abs=0.01)
