"""analysis/: istatistik, özet, karşılaştırma, tablo biçimleri ve uçtan uca rapor üretimi."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from helpers import tiny_config
from socbandit.analysis import plots
from socbandit.analysis.report import generate_report
from socbandit.analysis.stats import paired_wilcoxon
from socbandit.analysis.summary import paired_comparison, pareto_front, summary_table
from socbandit.analysis.tables import to_latex, to_markdown
from socbandit.config import AgentConfig
from socbandit.experiments.runner import ExperimentRunner
from socbandit.experiments.store import ResultStore


def _frame(seeds=30):
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(seeds):
        base = 100 + rng.normal(0, 5)
        rows += [
            {"condition": "base", "agent": "ref", "seed": seed, "regret_final": base},
            {"condition": "base", "agent": "better", "seed": seed, "regret_final": base - 10 + rng.normal(0, 1)},
            {"condition": "base", "agent": "same", "seed": seed, "regret_final": base},
        ]
    return pd.DataFrame(rows)


def test_paired_wilcoxon_handles_identical_samples():
    x = np.arange(10, dtype=float)
    assert paired_wilcoxon(x, x) == 1.0


def test_paired_comparison_detects_effect_and_holm_is_applied():
    result = paired_comparison(_frame(), "regret_final", "ref").set_index("agent")
    assert result.loc["better", "mean_diff"] == pytest.approx(-10, abs=1.0)
    assert result.loc["better", "p_holm"] < 0.001 and result.loc["better", "d_z"] < -3
    assert result.loc["same", "p_value"] == 1.0 and result.loc["same", "p_holm"] == 1.0
    assert (result["p_holm"] >= result["p_value"]).all()
    assert result.loc["better", "diff_ci_high"] < 0


def test_paired_comparison_pairs_by_seed_not_by_position():
    df = _frame(10)
    shuffled = df.sample(frac=1.0, random_state=1)
    a = paired_comparison(df, "regret_final", "ref").set_index("agent")["mean_diff"]
    b = paired_comparison(shuffled, "regret_final", "ref").set_index("agent")["mean_diff"]
    assert np.allclose(a.sort_index(), b.sort_index())


def test_summary_table_ci_contains_mean():
    table = summary_table(_frame(), "regret_final")
    assert (table["ci_low"] < table["mean"]).all() and (table["mean"] < table["ci_high"]).all()
    assert (table["n"] == 30).all()


def test_pareto_front_picks_non_dominated_points():
    points = np.array([[0.1, 0.9], [0.5, 0.5], [0.4, 0.4], [0.9, 0.1], [0.5, 0.4]])
    assert list(pareto_front(points)) == [0, 1, 3]


def test_tables_render():
    table = pd.DataFrame({"agent": ["a_b"], "mean": [1.23456]})
    assert "| a_b | 1.235 |" in to_markdown(table)
    latex = to_latex(table, caption="Test_1", label="tab:t")
    assert r"a\_b" in latex and r"\toprule" in latex and r"\label{tab:t}" in latex


def test_plot_functions_return_figures_on_synthetic_curves():
    rng = np.random.default_rng(0)
    rows = []
    for agent in ("a", "b"):
        for seed in range(4):
            rows.append({"condition": "c", "agent": agent, "seed": seed, "cum_regret": np.cumsum(rng.random(50)),
                         "ctr_overall": rng.random(), "one_minus_gini": rng.random(),
                         "cold_ctr_curve": rng.random(20), "warm_ctr_curve": rng.random(20)})
    df = pd.DataFrame(rows)
    for fig in (plots.plot_regret_curves(df), plots.plot_cold_start_curves(df), plots.plot_ctr_diversity_pareto(df)):
        assert isinstance(fig, Figure)


def _run(cfg, root):
    cfg.output_dir = root
    ExperimentRunner(cfg, ResultStore(root)).run()


def test_end_to_end_e2_style_report():
    with tempfile.TemporaryDirectory() as root:
        cfg = tiny_config(seeds=range(6), out=root)
        cfg.name = "e2_tiny"
        cfg.env_grid = {"users.homophily": [0.0, 0.9]}
        cfg.agents = [AgentConfig("linucb", "no_network", {"alpha": 1.0}),
                      AgentConfig("net_linucb", "net", {"alpha": 1.0}, {"neighbor_weight": [0.0, 0.5]})]
        _run(cfg, root)
        produced = generate_report(root, Path(root) / "report")["e2_tiny"]
        names = {p.name for p in produced}
        assert {"summary_regret_final.csv", "comparisons_vs_no_network.csv", "network_ablation.csv"} <= names
        assert any(n.startswith("heatmap__") and n.endswith("rel_regret.png") for n in names)
        assert any(n.startswith("regret__") for n in names) and any(n.startswith("cold__") for n in names)
        table = pd.read_csv(Path(root) / "report" / "e2_tiny" / "network_ablation.csv")
        # λ=0 ağ destekli ajan, ağsızla AYNI olmalı -> göreli regret farkı tam 0
        assert (table.loc[table["neighbor_weight"] == 0.0, "rel_regret"].abs() < 1e-12).all()


def test_end_to_end_e3_style_report():
    with tempfile.TemporaryDirectory() as root:
        cfg = tiny_config(seeds=range(4), out=root)
        cfg.name = "e3_tiny"
        cfg.env_grid = {"bots.ratio": [0.0, 0.2], "bots.placement": ["random", "hub"]}
        cfg.agents = [AgentConfig("linucb", "linucb_plain", {"alpha": 1.0}), AgentConfig("ucb1")]
        _run(cfg, root)
        names = {p.name for p in generate_report(root, Path(root) / "report")["e3_tiny"]}
        assert {"bot_degradation.csv", "bot_robustness.png", "comparisons_vs_linucb_plain.csv"} <= names
        degradation = pd.read_csv(Path(root) / "report" / "e3_tiny" / "bot_degradation.csv")
        assert set(degradation["placement"]) == {"random", "hub"} and set(degradation["ratio"]) == {0.2}


def _misspec_frame(sigmoid_penalty=0.2, seeds=20):
    rng = np.random.default_rng(1)
    rows = []
    for seed in range(seeds):
        for model, base in (("linear", 0.2), ("sigmoid", 0.2 + sigmoid_penalty)):
            random_regret = 1000.0 + rng.normal(0, 10)
            for agent, norm in (("random", 1.0), ("linucb", base + rng.normal(0, 0.01))):
                rows.append({"condition": f"behavior.click_model={model}", "cond_behavior.click_model": model,
                             "agent": agent, "seed": seed, "regret_final": norm * random_regret,
                             "meta_horizon": 100})
    return pd.DataFrame(rows).assign(cum_regret=lambda d: d["regret_final"].apply(lambda v: np.array([v])))


def test_regret_norm_is_relative_to_random_in_same_condition_and_seed():
    from socbandit.analysis.prepare import prepare
    df = prepare(_misspec_frame())
    assert (df.loc[df["agent"] == "random", "regret_norm"] == 1.0).all()
    assert df.loc[(df["agent"] == "linucb") & (df["cond_behavior.click_model"] == "linear"), "regret_norm"].mean() \
        == pytest.approx(0.2, abs=0.01)


def test_model_misspecification_table_detects_penalty():
    from socbandit.analysis.prepare import prepare
    from socbandit.analysis.summary import model_misspecification_table
    table = model_misspecification_table(prepare(_misspec_frame(0.2)))
    row = table.iloc[0]
    assert row["agent"] == "linucb" and row["mean_diff"] == pytest.approx(0.2, abs=0.01)
    assert row["p_holm"] < 0.001 and row["diff_ci_low"] > 0.15
    none = model_misspecification_table(prepare(_misspec_frame(0.0))).iloc[0]
    assert abs(none["mean_diff"]) < 0.01


def test_phase_boundary_finds_lowest_homophily_with_a_gain():
    import pandas as pd
    from socbandit.analysis.summary import phase_boundary_table
    rows = []
    for noise, gains in ((0.0, {0.0: 0.2, 0.5: 0.1, 0.9: -0.1}), (0.6, {0.0: 0.1, 0.5: -0.05, 0.9: -0.2})):
        for h, best in gains.items():
            rows += [{"cond_users.profile_noise_sd": noise, "cond_users.homophily": h, "variant": "λ=0.25", "rel_regret": best},
                     {"cond_users.profile_noise_sd": noise, "cond_users.homophily": h, "variant": "λ=1", "rel_regret": best + 0.3}]
    out = phase_boundary_table(pd.DataFrame(rows))
    by_noise = out.groupby("cond_users.profile_noise_sd")["boundary_h"].first()
    assert by_noise[0.0] == 0.9 and by_noise[0.6] == 0.5
    assert set(out["best_variant"]) == {"λ=0.25"}


def test_phase_boundary_ignores_shuffled_controls():
    import pandas as pd
    from socbandit.analysis.summary import phase_boundary_table
    rows = [{"cond_users.homophily": 0.0, "agent": "block_mean", "variant": "block_mean", "rel_regret": 0.1},
            {"cond_users.homophily": 0.0, "agent": "block_shuffled", "variant": "block_shuffled", "rel_regret": -0.5}]
    out = phase_boundary_table(pd.DataFrame(rows))
    assert out["best_variant"].tolist() == ["block_mean"] and out["boundary_h"].isna().all()


def test_ablation_keeps_agents_with_the_same_weight_apart():
    import pandas as pd
    from socbandit.analysis.summary import network_ablation_table, variant_order
    rows = []
    for seed in (0, 1):
        rows += [{"condition": "c", "seed": seed, "agent": "no_network", "regret_final": 100.0, "param_neighbor_weight": float("nan")},
                 {"condition": "c", "seed": seed, "agent": "net_mean[neighbor_weight=0.25]", "regret_final": 90.0, "param_neighbor_weight": 0.25},
                 {"condition": "c", "seed": seed, "agent": "net_shuffled[neighbor_weight=0.25]", "regret_final": 110.0, "param_neighbor_weight": 0.25},
                 {"condition": "c", "seed": seed, "agent": "block_mean", "regret_final": 95.0, "param_neighbor_weight": float("nan")}]
    table = network_ablation_table(pd.DataFrame(rows), "no_network")
    by_variant = table.set_index("variant")["rel_regret"]
    assert by_variant["net_mean λ=0.25"] == pytest.approx(-0.10)
    assert by_variant["net_shuffled λ=0.25"] == pytest.approx(0.10)
    assert variant_order(table) == ["net_mean λ=0.25", "block_mean", "net_shuffled λ=0.25"]


def test_social_contribution_pairs_real_and_shuffled_per_seed():
    import pandas as pd
    from socbandit.analysis.summary import social_contribution_table
    rows = []
    for seed in range(6):
        rows += [{"condition": "c", "cond_users.homophily": 0.9, "seed": seed, "agent": "no_network", "regret_final": 100.0 + seed},
                 {"condition": "c", "cond_users.homophily": 0.9, "seed": seed, "agent": "net_mean[neighbor_weight=0.25]", "regret_final": 90.0 + seed},
                 {"condition": "c", "cond_users.homophily": 0.9, "seed": seed, "agent": "net_shuffled[neighbor_weight=0.25]", "regret_final": 105.0 + seed},
                 {"condition": "c", "cond_users.homophily": 0.9, "seed": seed, "agent": "block_mean", "regret_final": 99.0 + seed},
                 {"condition": "c", "cond_users.homophily": 0.9, "seed": seed, "agent": "block_shuffled", "regret_final": 99.0 + seed}]
    out = social_contribution_table(pd.DataFrame(rows), "no_network").set_index("agent")
    mean_ref = 100.0 + 2.5
    assert out.loc["net_mean[neighbor_weight=0.25]", "control"] == "net_shuffled[neighbor_weight=0.25]"
    assert out.loc["net_mean[neighbor_weight=0.25]", "social"] == pytest.approx(-15.0 / mean_ref)
    assert out.loc["block_mean", "social"] == pytest.approx(0.0)
    assert set(out.columns) >= {"p_holm", "social_ci_low", "social_ci_high", "d_z", "cond_users.homophily"}


def test_head_to_head_compares_challenger_with_each_opponent_and_marks_best():
    import pandas as pd

    from socbandit.analysis.summary import head_to_head_table
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(12):
        noise = float(rng.normal(0, 0.5))
        for agent, value in [("no_network", 100.0), ("net_mean[neighbor_weight=0.25]", 95.0),
                             ("block_laplacian", 97.0), ("hans_mean", 90.0), ("hans_shuffled", 80.0)]:
            rows.append({"condition": "c", "cond_users.homophily": 0.9, "seed": seed, "agent": agent,
                         "regret_final": value + seed + noise})
    out = head_to_head_table(pd.DataFrame(rows), "hans_mean", "no_network").set_index("opponent")
    assert "hans_shuffled" not in out.index                       # kontrol rakip sayılmaz
    # ölçek: referans ortalaması (≈105,5)
    assert out.loc["net_mean[neighbor_weight=0.25]", "diff"] == pytest.approx(-5.0 / 105.5, rel=0.02)
    assert bool(out.loc["net_mean[neighbor_weight=0.25]", "best_opponent"])
    assert not bool(out.loc["block_laplacian", "best_opponent"])
    assert (out["verdict"] == "kazanır").all()



def test_curve_matrix_truncates_curves_of_different_horizons():
    import pandas as pd

    from socbandit.analysis.prepare import curve_matrix
    group = pd.DataFrame({"cum_regret": [np.arange(5.0), np.arange(4.0)],
                          "cum_regret__idx": [np.arange(0, 50, 10), np.arange(0, 40, 10)]})
    matrix, x = curve_matrix(group, "cum_regret")
    assert matrix.shape == (2, 4) and x.tolist() == [1.0, 11.0, 21.0, 31.0]
