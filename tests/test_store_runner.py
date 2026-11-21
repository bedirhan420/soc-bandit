"""Hafta 3: ResultStore, ExperimentRunner (checkpoint, tekilleştirme), tuning."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from helpers import CONFIGS, tiny_config
from socbandit.config import AgentConfig, load_config
from socbandit.experiments.loop import RunResult
from socbandit.experiments.runner import ExperimentRunner, dedupe_conditions, expand_agents, expand_conditions
from socbandit.experiments.store import ResultStore, condition_id, parse_condition
from socbandit.experiments.tuning import tune_agent


def test_store_roundtrip_and_curve_downsampling():
    with tempfile.TemporaryDirectory() as root:
        store = ResultStore(root)
        curve = np.arange(5000, dtype=float)
        store.save("exp", "base", "agent", 3, RunResult({"cum_regret": curve, "ctr_overall": 0.25}, {"k": 1}))
        assert store.exists("exp", "base", "agent", 3) and not store.exists("exp", "base", "agent", 4)
        df = store.load_all("exp")
        row = df.iloc[0]
        assert row["seed"] == 3 and row["ctr_overall"] == 0.25 and row["meta_k"] == 1
        assert row["cum_regret"][-1] == curve[-1] and len(row["cum_regret"]) < 5000     # son nokta korunur
        assert row["cum_regret__idx"][-1] == 4999
        assert not list(Path(root).rglob("tmp_*"))                                      # atomik yazma


def test_condition_id_roundtrip():
    assignment = {"users.homophily": 0.5, "network.kind": "watts_strogatz"}
    assert parse_condition(condition_id(assignment)) == assignment
    assert condition_id({}) == "base" and parse_condition("base") == {}


def test_dedupe_removes_irrelevant_bot_conditions():
    cfg = load_config(CONFIGS / "e3_bot_robustness.yaml")
    raw = expand_conditions(cfg)
    assert len(raw) == 20 and len(dedupe_conditions(raw)) == 17


def test_expand_agents_labels_and_grid():
    cfg = load_config(CONFIGS / "e1_baselines.yaml")
    labels = [a.label for a in expand_agents(cfg.agents)]
    assert len(labels) == 18 and len(set(labels)) == 18 and "ucb1[c=0.1]" in labels


def test_runner_end_to_end_checkpoint_and_manifest():
    with tempfile.TemporaryDirectory() as root:
        cfg = tiny_config(out=root)
        runner = ExperimentRunner(cfg, ResultStore(root))
        assert len(runner.plan()) == 4                                   # 2 ajan × 2 tohum
        runner.run()
        files = sorted(Path(root).rglob("seed_*.npz"))
        assert len(files) == 4 and not runner.plan()
        stamp = {f: os.path.getmtime(f) for f in files}
        runner.run()                                                     # ikinci çalıştırma: hiçbir şey yeniden koşmaz
        assert stamp == {f: os.path.getmtime(f) for f in files}
        manifest = json.loads((Path(root) / cfg.name / "manifest.json").read_text(encoding="utf-8"))
        assert "git_sha" in manifest and "numpy" in manifest
        df = ResultStore(root).load_all(cfg.name)
        assert len(df) == 4 and {"cum_regret", "ctr_overall", "cold_auc", "one_minus_gini"} <= set(df.columns)
        # CRN: aynı tohumda tüm ajanlar aynı dünyayı görmüş olmalı
        for _, group in df.groupby("seed"):
            assert group["meta_world_gap"].nunique() == 1 and group["meta_world_n_cold"].nunique() == 1


def test_runner_resume_with_more_seeds_and_config_change_guard():
    with tempfile.TemporaryDirectory() as root:
        ExperimentRunner(tiny_config(seeds=(0,), out=root), ResultStore(root)).run()
        more = tiny_config(seeds=(0, 1), out=root)
        assert len(ExperimentRunner(more, ResultStore(root)).plan()) == 2    # yalnız yeni tohum
        ExperimentRunner(more, ResultStore(root)).run()
        changed = tiny_config(seeds=(0, 1), out=root)
        changed.slate_size = 3
        with pytest.raises(RuntimeError):
            ExperimentRunner(changed, ResultStore(root)).run()


def test_runner_rejects_duplicate_agent_labels():
    with tempfile.TemporaryDirectory() as root:
        cfg = tiny_config(out=root)
        cfg.agents = [AgentConfig("ucb1"), AgentConfig("ucb1")]
        with pytest.raises(ValueError):
            ExperimentRunner(cfg, ResultStore(root)).plan()


def test_tuning_requires_disjoint_seeds_and_picks_best():
    cfg = tiny_config(n_users=40, rounds_per_user=5, seeds=(0, 1))
    agent = AgentConfig("epsilon_greedy", grid={"epsilon": [0.0, 0.1, 0.9]})
    with pytest.raises(ValueError):
        tune_agent(cfg, agent, [1, 2])
    outcome = tune_agent(cfg, agent, [10000, 10001])
    assert len(outcome["table"]) == 3
    assert outcome["best"]["mean"] == min(r["mean"] for r in outcome["table"])
    assert outcome["best"]["params"]["epsilon"] != 0.9                   # çok keşfeden ajan en iyi olamaz


def test_all_yaml_seed_sets_are_disjoint_from_tuning_seeds():
    for path in CONFIGS.glob("*.yaml"):
        if path.name == "base.yaml":
            continue
        cfg = load_config(path)
        assert not set(cfg.seeds) & set(cfg.tuning_seeds), path.name
