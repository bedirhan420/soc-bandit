"""Düzeltme denemesi: maruziyete göre düzeltilmiş tıklama geçmişi.

Teşhis: σ=0'daki zarar, soğuk kullanıcının İLK tıklamalarında komşu bilgisi kullanılınca oluşuyor ve sonra
büyüyor — erken komşu-etkili öneriler kullanıcının tıklama geçmişini gösterilen içeriğe doğru saptırıyor
(maruziyet yanlılığı). Geçmişi 'kaç kez tıkladı' yerine 'gösterildiğinde ne sıklıkla tıkladı' (konu başına CTR)
ile özetlemek bu yanlılığı azaltmalı. Burada HANS'a, geçmişi CTR-düzeltilmiş sözde sayılarla gösteren bir
görünüm verilir (n aynı, dağılım CTR'ye göre).
"""
import copy
import sys

import numpy as np

from socbandit.agents.linear import LinUCBAgent
from socbandit.agents.weighters import UniformWeighter
from socbandit.bootstrap import load_plugins
from socbandit.config import AgentConfig, load_config, set_by_path
from socbandit.core.interfaces import ObservableState
from socbandit.core.seeding import SeedManager
from socbandit.environment import state as state_mod
from socbandit.experiments.compose import build_agent, build_env
from socbandit.features.context import InteractionContextBuilder
from socbandit.features.hans import HANSRepresentation

load_plugins()
SMOOTH = 1.0

_orig_init, _orig_record = state_mod.ObservedStateStore.__init__, state_mod.ObservedStateStore.record


def _init(self, graph, profiles, cold):
    _orig_init(self, graph, profiles, cold)
    self._exposure = np.zeros_like(self._history)


def _record(self, user_id, slate_vectors, rewards):
    _orig_record(self, user_id, slate_vectors, rewards)
    self._exposure[user_id] += slate_vectors.sum(axis=0)


state_mod.ObservedStateStore.__init__, state_mod.ObservedStateStore.record = _init, _record


class ExposureView(ObservableState):
    def __init__(self, st):
        self._s = st

    n_topics = property(lambda self: self._s.n_topics)
    n_users = property(lambda self: self._s.n_users)

    def profile(self, u):
        return self._s.profile(u)

    def history(self, u):
        h = self._s._history[u]
        n = h.sum()
        if n <= 0:
            return h
        e = self._s._exposure[u]
        ctr_bar = n / max(e.sum(), 1e-12)
        ctr = (h + SMOOTH * ctr_bar) / (e + SMOOTH)         # konu başına düzeltilmiş tıklama oranı
        return n * ctr / ctr.sum()

    def n_interactions(self, u):
        return self._s.n_interactions(u)

    def neighbors(self, u):
        return self._s.neighbors(u)

    def degree(self, u):
        return self._s.degree(u)


class ExposureHANS(HANSRepresentation):
    def __init__(self, **kw):
        super().__init__(**kw)
        self._views = {}

    def _wrap(self, st):
        if id(st) not in self._views:
            self._views = {id(st): ExposureView(st)}
        return self._views[id(st)]

    def represent(self, u, st):
        return super().represent(u, self._wrap(st))


h, sigma, net = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
seeds = [int(s) for s in sys.argv[4].split(",")]
cfg = copy.deepcopy(load_config("configs/e2c_hans.yaml"))
for k, v in {"users.homophily": h, "users.profile_noise_sd": sigma, "network.kind": net}.items():
    set_by_path(cfg.env, k, v)
makers = {
    "no_network": lambda: build_agent(AgentConfig("linucb", "x", {"alpha": 4.0})),
    "hans_self": lambda: build_agent(AgentConfig("hans_linucb", "x", {"alpha": 4.0, "use_neighbors": False})),
    "hans_mean": lambda: build_agent(AgentConfig("hans_linucb", "x", {"alpha": 4.0})),
    "hansX_self": lambda: LinUCBAgent(InteractionContextBuilder(ExposureHANS(use_neighbors=False)), 4.0, 1.0, UniformWeighter()),
    "hansX_mean": lambda: LinUCBAgent(InteractionContextBuilder(ExposureHANS()), 4.0, 1.0, UniformWeighter()),
}
res = {}
for name, mk in makers.items():
    regs = []
    for seed in seeds:
        env, agent = build_env(cfg, seed), mk()
        env.reset()
        agent.reset(SeedManager(seed).generator(f"agent:{name}"))
        c = w = 0.0
        while (obs := env.next_observation()) is not None:
            slate = agent.select(obs, env.slate_size)
            info = env.step(obs, slate)
            agent.update(obs, slate, info.rewards)
            if not info.is_bot:
                r = info.optimal_expected - float(info.expected_rewards.sum())
                c, w = (c + r, w) if info.is_cold_user else (c, w + r)
        regs.append((c, w))
    res[name] = np.array(regs)
b = res["no_network"].sum(axis=1)
print(f"h={h} σ={sigma} {net}: ağsıza göre (%)")
for k, v in res.items():
    d = (v - res["no_network"]) / b[:, None] * 100
    print(f"  {k:11s} toplam {d.sum(axis=1).mean():+.2f}   soğuk {d[:, 0].mean():+.2f}   profilli {d[:, 1].mean():+.2f}")
