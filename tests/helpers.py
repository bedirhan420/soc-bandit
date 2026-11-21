"""Test yardımcıları: küçük ortam kurucu ve oracle ajan."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from socbandit.config import AgentConfig, load_config, set_by_path
from socbandit.core.interfaces import BanditAgent, RecEnvironment
from socbandit.core.seeding import SeedManager
from socbandit.core.types import FloatArray, IntArray, Observation, StepInfo
from socbandit.environment.builder import EnvironmentBuilder

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


LINEAR_E0 = {
    "behavior.click_model": "linear", "behavior.click_params": {"scale": 1.0, "offset": 0.0},
    "users.homophily": 0.0, "users.cold_start_fraction": 0.0, "users.profile_noise_sd": 0.0,
}


def make_env(seed: int = 0, n_users: int = 60, rounds_per_user: int = 20, bot_ratio: float = 0.0,
             bot_behavior: str = "untargeted_random", cold: float = 0.2, overrides=None):
    cfg = load_config(CONFIGS / "smoke.yaml")
    for dotted, value in (overrides or {}).items():
        set_by_path(cfg.env, dotted, value)
    cfg.env.network.n_users = n_users
    cfg.env.bots.ratio = bot_ratio
    cfg.env.bots.behavior = bot_behavior
    if "users.cold_start_fraction" not in (overrides or {}):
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


class BernoulliBanditEnv(RecEnvironment):
    """Durağan, kullanıcıdan bağımsız Bernoulli haydut (klasik ajan doğrulaması için)."""

    def __init__(self, probs, horizon: int, slate_size: int = 1, seed: int = 0) -> None:
        self._p = np.asarray(probs, dtype=float)
        self._h, self._k, self._t = horizon, slate_size, 0
        self._u = np.random.default_rng(seed).random((horizon, self._p.size))   # CRN bandı

    @property
    def slate_size(self) -> int:
        return self._k

    @property
    def horizon(self) -> int:
        return self._h

    def reset(self) -> None:
        self._t = 0

    def next_observation(self):
        if self._t >= self._h:
            return None
        n = self._p.size
        return Observation(self._t, 0, np.arange(n, dtype=np.int64), np.zeros((n, 1)), None)  # type: ignore[arg-type]

    def step(self, obs, slate):
        slate = np.asarray(slate, dtype=np.int64)
        expected = self._p[slate]
        info = StepInfo(
            round_idx=self._t, user_id=0, is_bot=False, is_cold_user=False, user_interaction_idx=self._t,
            slate=slate, slate_vectors=np.zeros((slate.size, 1)),
            rewards=(self._u[self._t, slate] < expected).astype(float), expected_rewards=expected,
            optimal_expected=float(np.sort(self._p)[-self._k:].sum()),
        )
        self._t += 1
        return info


def tiny_config(n_users: int = 40, rounds_per_user: int = 3, seeds=(0, 1), agents=("random", "ucb1"), out="results"):
    cfg = load_config(CONFIGS / "smoke.yaml")
    cfg.env.network.n_users = n_users
    cfg.rounds_per_user, cfg.seeds, cfg.output_dir = rounds_per_user, list(seeds), out
    cfg.agents = [AgentConfig(name=a) for a in agents]
    return cfg
