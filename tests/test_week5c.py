"""Bot koşullarında tur başı pişmanlık ve YAML ajanlarının gerçekten koşabildiği."""
import numpy as np
import pandas as pd
import pytest

from helpers import CONFIGS, make_env
from socbandit.analysis.prepare import prepare
from socbandit.bootstrap import load_plugins
from socbandit.config import load_config
from socbandit.core.registries import AGENTS
from socbandit.core.seeding import SeedManager
from socbandit.experiments.compose import build_env
from socbandit.experiments.loop import SimulationLoop
from socbandit.experiments.runner import dedupe_conditions, expand_agents, expand_conditions
from socbandit.metrics.collectors import CumulativeRegret


def _regret(ratio, seed=0):
    env, _ = make_env(seed, n_users=120, rounds_per_user=40, bot_ratio=ratio)
    out = SimulationLoop(env, AGENTS.create("random"), [CumulativeRegret()]).run(SeedManager(1).generator("agent"))
    return out.metrics


def test_cumulative_regret_shrinks_with_bots_but_rate_does_not():
    clean, noisy = _regret(0.0), _regret(0.3)
    assert noisy["genuine_rounds"] < 0.8 * clean["genuine_rounds"]
    assert noisy["cum_regret"][-1] < 0.8 * clean["cum_regret"][-1]          # sahte "iyileşme" (artefakt)
    rate_clean = clean["cum_regret"][-1] / clean["genuine_rounds"]
    rate_noisy = noisy["cum_regret"][-1] / noisy["genuine_rounds"]
    assert rate_noisy == pytest.approx(rate_clean, rel=0.05)                 # tur başı oran değişmez


def test_prepare_adds_regret_rate_with_and_without_genuine_rounds():
    row = {"condition": "c", "agent": "a", "seed": 0, "cum_regret": np.array([1.0, 3.0]), "meta_horizon": 2}
    assert prepare(pd.DataFrame([row]))["regret_rate"].iloc[0] == pytest.approx(1.5)          # eski sonuçlar
    row["genuine_rounds"] = 1.0
    assert prepare(pd.DataFrame([row]))["regret_rate"].iloc[0] == pytest.approx(3.0)


def test_trust_c_shortcut_enables_defense():
    load_plugins()
    assert type(AGENTS.create("linucb", trust_c=0.05).weighter).__name__ == "TrustRadiusWeighter"
    assert type(AGENTS.create("net_linucb", trust_c=0.05).weighter).__name__ == "TrustRadiusWeighter"
    assert type(AGENTS.create("linucb").weighter).__name__ == "UniformWeighter"


def test_every_agent_of_every_yaml_actually_runs_a_few_rounds():
    """NotImplementedError gövdeli (henüz yazılmamış) ajanlar YAML'a sızmasın."""
    load_plugins()
    for path in sorted(CONFIGS.glob("*.yaml")):
        if path.name == "base.yaml":
            continue
        cfg = load_config(path)
        if cfg.env.track != "content":
            continue
        for _, condition_cfg in dedupe_conditions(expand_conditions(cfg))[:2]:
            condition_cfg.env.network.n_users, condition_cfg.rounds_per_user = 40, 2
            for agent_cfg in expand_agents(cfg.agents):
                env = build_env(condition_cfg, seed=0)
                agent = AGENTS.create(agent_cfg.name, **agent_cfg.params)
                SimulationLoop(env, agent, []).run(SeedManager(0).generator("agent"))
