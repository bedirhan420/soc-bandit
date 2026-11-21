"""Composition root: konfigürasyon -> somut nesneler (tek bağımlılık-enjeksiyon noktası)."""
from __future__ import annotations

from socbandit.bootstrap import load_plugins
from socbandit.config import AgentConfig, ExperimentConfig
from socbandit.core.interfaces import BanditAgent, Metric, RecEnvironment
from socbandit.core.registries import AGENTS, METRICS
from socbandit.core.seeding import SeedManager
from socbandit.environment.builder import EnvironmentBuilder


def build_env(cfg: ExperimentConfig, seed: int) -> RecEnvironment:
    load_plugins()
    return EnvironmentBuilder(cfg.env, SeedManager(seed), cfg.rounds_per_user, cfg.slate_size).build()


def build_agent(agent_cfg: AgentConfig) -> BanditAgent:
    load_plugins()
    return AGENTS.create(agent_cfg.name, **agent_cfg.params)


def build_metrics(cfg: ExperimentConfig) -> list[Metric]:
    load_plugins()
    return [METRICS.create(name, **({"n_items": cfg.env.catalog.n_items} if name == "exposure_diversity" else {}))
            for name in cfg.metrics]
