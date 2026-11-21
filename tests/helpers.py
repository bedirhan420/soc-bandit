"""Test yardımcıları: küçük ortam kurucu ve oracle ajan."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from socbandit.config import load_config
from socbandit.core.interfaces import BanditAgent
from socbandit.core.types import FloatArray, IntArray, Observation
from socbandit.environment.builder import EnvironmentBuilder
from socbandit.core.seeding import SeedManager

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def make_env(seed: int = 0, n_users: int = 60, rounds_per_user: int = 20, bot_ratio: float = 0.0,
             bot_behavior: str = "untargeted_random", cold: float = 0.2):
    cfg = load_config(CONFIGS / "smoke.yaml")
    cfg.env.network.n_users = n_users
    cfg.env.bots.ratio = bot_ratio
    cfg.env.bots.behavior = bot_behavior
    cfg.env.users.cold_start_fraction = cold
    builder = EnvironmentBuilder(cfg.env, SeedManager(seed), rounds_per_user, cfg.slate_size)
    return builder.build(), builder


class OracleAgent(BanditAgent):
    """Gerçek olasılıkları bilen üst sınır ajanı (yalnız testte; env.oracle_slate kullanır)."""

    name = "oracle"

    def __init__(self, env) -> None:
        self._env = env

    def reset(self, rng: np.random.Generator) -> None:
        return None

    def select(self, obs: Observation, k: int) -> IntArray:
        return self._env.oracle_slate(obs.user_id)

    def update(self, obs: Observation, slate: IntArray, rewards: FloatArray) -> None:
        return None
