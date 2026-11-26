"""Pişmanlığı kullanıcı grubuna ve etkileşim sırasına göre ayırır (HANS'ın σ=0 zararı nereden geliyor?)."""
import copy
import sys

import numpy as np

from socbandit.bootstrap import load_plugins
from socbandit.config import AgentConfig, load_config, set_by_path
from socbandit.core.seeding import SeedManager
from socbandit.experiments.compose import build_agent, build_env

load_plugins()
h, sigma, net = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
seeds = [int(s) for s in sys.argv[4].split(",")]
extra = sys.argv[5] if len(sys.argv) > 5 else ""
agents = [AgentConfig("linucb", "no_network", {"alpha": 4.0}),
          AgentConfig("hans_linucb", "hans_self", {"alpha": 4.0, "use_neighbors": False}),
          AgentConfig("hans_linucb", "hans_mean", {"alpha": 4.0})]
if extra:
    agents.append(AgentConfig("hans_linucb", "hans_v2", {"alpha": 4.0, "neighbor_source": "self"}))
cfg = copy.deepcopy(load_config("configs/e2c_hans.yaml"))
for k, v in {"users.homophily": h, "users.profile_noise_sd": sigma, "network.kind": net}.items():
    set_by_path(cfg.env, k, v)
buckets = [(0, 5), (5, 20), (20, 10**9)]
out = {}
for a in agents:
    acc = np.zeros((len(seeds), 2, len(buckets)))
    for si, seed in enumerate(seeds):
        env = build_env(cfg, seed)
        agent = build_agent(a)
        env.reset()
        agent.reset(SeedManager(seed).generator(f"agent:{a.label}"))
        while (obs := env.next_observation()) is not None:
            slate = agent.select(obs, env.slate_size)
            info = env.step(obs, slate)
            agent.update(obs, slate, info.rewards)
            if info.is_bot:
                continue
            reg = info.optimal_expected - float(info.expected_rewards.sum())
            b = next(i for i, (lo, hi) in enumerate(buckets) if lo <= info.user_interaction_idx < hi)
            acc[si, int(info.is_cold_user), b] += reg
    out[a.label] = acc
base = out["no_network"]
print(f"h={h} σ={sigma} {net} tohumlar={seeds}: ağsıza göre pişmanlık farkı (toplam ağsız pişmanlığın %'si)")
tot = base.sum(axis=(1, 2))
for k, v in out.items():
    if k == "no_network":
        continue
    d = ((v - base) / tot[:, None, None]).mean(axis=0) * 100
    cells = "  ".join(f"{g}/{lo}-{hi if hi < 10**9 else '∞'}: {d[gi, bi]:+.2f}"
                      for gi, g in enumerate(("profilli", "soğuk")) for bi, (lo, hi) in enumerate(buckets))
    print(f"  {k:10s} toplam {d.sum():+.2f}  |  {cells}")
