"""Demo arayüzünün simülasyon katmanı: senaryo -> koşu -> özet (Streamlit gerektirmez)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from simulate import AGENTS, PRESETS, Scenario, run_one, social_contribution, summarize  # noqa: E402


def test_scenario_config_applies_fields():
    sc = Scenario(network="watts_strogatz", n_users=100, homophily=0.9, profile_noise=0.6,
                  bot_ratio=0.1, bot_placement="hub", bot_behavior="camouflage", rounds_per_user=10)
    cfg = sc.config()
    assert cfg.env.network.kind == "watts_strogatz" and cfg.env.network.n_users == 100
    assert cfg.env.users.homophily == 0.9 and cfg.env.users.profile_noise_sd == 0.6
    assert cfg.env.bots.placement == "hub" and cfg.env.bots.behavior == "camouflage"
    assert sc.without_bots().bot_ratio == 0.0


def test_presets_reference_known_agents():
    for p in PRESETS.values():
        assert all(a in AGENTS for a in p["agents"])


def test_run_and_summarize_small():
    sc = Scenario(n_users=100, homophily=0.9, rounds_per_user=5)
    agents = ["LinUCB-IND", "HANS-θ", "HANS-θ, karıştırılmış graf"]
    runs = [run_one(sc, a, s) for a in agents for s in (1, 2)]
    assert all(np.isfinite(r.regret) and r.regret >= 0 for r in runs)
    table = summarize(runs, "LinUCB-IND")
    assert list(table["Ajan"]) == agents
    assert np.isnan(table.set_index("Ajan").loc["LinUCB-IND"].get("Referansa göre %", np.nan))
    assert social_contribution(runs, "LinUCB-IND") is not None
    # aynı tohum aynı sonucu verir (eşleştirilmiş tasarım)
    assert run_one(sc, "HANS-θ", 1).regret == runs[2].regret
