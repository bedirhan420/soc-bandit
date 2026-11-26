"""Mekanizma testi: soğuk kullanıcıdaki zarar, komşuların SÜREGELEN etkisinden mi, yoksa erken
komşu-etkili önerilerin tıklama geçmişini kalıcı biçimde saptırmasından (geri besleme) mı geliyor?
  hans_early: komşu bilgisi yalnızca kullanıcının ilk K tıklamasına kadar (sonra λ = 0)
  hans_late : komşu bilgisi yalnızca K tıklamadan SONRA
"""
import copy
import sys

import numpy as np

from socbandit.agents.linear import LinUCBAgent
from socbandit.bootstrap import load_plugins
from socbandit.config import AgentConfig, load_config, set_by_path
from socbandit.core.seeding import SeedManager
from socbandit.experiments.compose import build_agent, build_env
from socbandit.features.context import InteractionContextBuilder
from socbandit.features.hans import HANSRepresentation
from socbandit.agents.weighters import UniformWeighter

load_plugins()
K = 3


class Gated(HANSRepresentation):
    """Komşu özetini yalnızca temsil hesabında kapatır; havuz istatistikleri (C, V_N) hep tam veriyle."""

    def __init__(self, mode):
        super().__init__()
        self.mode, self._block = mode, False

    def _estimate(self, user_id, state):
        n = float(np.asarray(state.history(user_id)).sum())
        self._block = not ((n < K) if self.mode == "early" else (n >= K))
        try:
            return super()._estimate(user_id, state)
        finally:
            self._block = False

    def _pool(self, state, view):
        saved, self._block = self._block, False
        try:
            return super()._pool(state, view)
        finally:
            self._block = saved

    def _neighbor_summary(self, user_id, view, st):
        if self._block:
            return super()._neighbor_summary(user_id, view, st).__class__(np.full(view.n_topics, 1 / view.n_topics), 0.0, 0)
        return super()._neighbor_summary(user_id, view, st)


h, sigma, net = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
seeds = [int(s) for s in sys.argv[4].split(",")]
cfg = copy.deepcopy(load_config("configs/e2c_hans.yaml"))
for k, v in {"users.homophily": h, "users.profile_noise_sd": sigma, "network.kind": net}.items():
    set_by_path(cfg.env, k, v)
makers = {
    "no_network": lambda: build_agent(AgentConfig("linucb", "x", {"alpha": 4.0})),
    "hans_self": lambda: build_agent(AgentConfig("hans_linucb", "x", {"alpha": 4.0, "use_neighbors": False})),
    "hans_mean": lambda: build_agent(AgentConfig("hans_linucb", "x", {"alpha": 4.0})),
    "hans_early": lambda: LinUCBAgent(InteractionContextBuilder(Gated("early")), 4.0, 1.0, UniformWeighter()),
    "hans_late": lambda: LinUCBAgent(InteractionContextBuilder(Gated("late")), 4.0, 1.0, UniformWeighter()),
}
res = {}
for name, mk in makers.items():
    regs = []
    for seed in seeds:
        env, agent = build_env(cfg, seed), mk()
        env.reset()
        agent.reset(SeedManager(seed).generator(f"agent:{name}"))
        cold_reg = warm_reg = 0.0
        while (obs := env.next_observation()) is not None:
            slate = agent.select(obs, env.slate_size)
            info = env.step(obs, slate)
            agent.update(obs, slate, info.rewards)
            if not info.is_bot:
                r = info.optimal_expected - float(info.expected_rewards.sum())
                if info.is_cold_user:
                    cold_reg += r
                else:
                    warm_reg += r
        regs.append((cold_reg, warm_reg))
    res[name] = np.array(regs)
b = res["no_network"].sum(axis=1)
print(f"h={h} σ={sigma} {net} K={K}: ağsıza göre (%; soğuk + profilli = toplam)")
for k, v in res.items():
    d = (v - res["no_network"]) / b[:, None] * 100
    print(f"  {k:11s} toplam {d.sum(axis=1).mean():+.2f}   soğuk {d[:, 0].mean():+.2f}   profilli {d[:, 1].mean():+.2f}")
