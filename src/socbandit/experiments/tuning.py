"""Hiperparametre ayarı: ADİL ve ayrık tohumlarla (test tohumlarına SIZINTI YOK)."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

from socbandit.config import AgentConfig, ExperimentConfig
from socbandit.experiments.runner import expand_agents, run_single


def tune_agent(cfg: ExperimentConfig, agent: AgentConfig, tuning_seeds: list[int],
               objective: str = "cum_regret_final") -> dict[str, Any]:
    """Her ajan için AYNI bütçeli (aynı ızgara boyutu, aynı tohumlar) arama; en iyi parametreyi döndür.

    Kural: tuning_seeds (10000+) ile değerlendirme tohumları (0–29) KESİŞMEZ.
    Ayar, temel koşulda (env_grid yok sayılır) yapılır; seçilen parametre tüm koşullara uygulanır.
    """
    if objective != "cum_regret_final":
        raise ValueError(f"Desteklenen hedef: cum_regret_final (verilen: {objective})")
    overlap = set(tuning_seeds) & set(cfg.seeds)
    if overlap:
        raise ValueError(f"Ayar tohumları değerlendirme tohumlarıyla kesişiyor: {sorted(overlap)}")
    tuning_cfg = copy.deepcopy(cfg)
    tuning_cfg.metrics, tuning_cfg.env_grid = ["cumulative_regret"], {}
    table: list[dict[str, Any]] = []
    for candidate in expand_agents([agent]):
        finals = np.array([float(run_single(tuning_cfg, candidate, s).metrics["cum_regret"][-1])
                           for s in tuning_seeds])
        table.append({"label": candidate.label, "params": candidate.params,
                      "mean": float(finals.mean()), "sd": float(finals.std(ddof=1)) if finals.size > 1 else 0.0})
    best = min(table, key=lambda row: row["mean"])
    return {"agent": agent.name, "objective": objective, "tuning_seeds": tuning_seeds,
            "best": best, "table": table}
