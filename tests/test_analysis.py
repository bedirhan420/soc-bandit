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
