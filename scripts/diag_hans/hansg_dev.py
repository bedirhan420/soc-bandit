"""HANS-G geliştirme kontrolü (yalnız tohum 0–2): kapı σ=0 zararını kapatıp yüksek h kazancını koruyor mu?"""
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
gate_params = eval(sys.argv[5]) if len(sys.argv) > 5 else {}
cfg = copy.deepcopy(load_config("configs/e2c_hans.yaml"))
for k, v in {"users.homophily": h, "users.profile_noise_sd": sigma, "network.kind": net}.items():
    set_by_path(cfg.env, k, v)
agents = [AgentConfig("linucb", "no_network", {"alpha": 4.0}),
          AgentConfig("hans_linucb", "hans_self", {"alpha": 4.0, "use_neighbors": False}),
          AgentConfig("hans_linucb", "hans_mean", {"alpha": 4.0}),
          AgentConfig("hans_gate_linucb", "hans_gate", {"alpha": 4.0, **gate_params})]
res, diag = {}, {}
for a in agents:
    regs = []
    for seed in seeds:
        env, agent = build_env(cfg, seed), build_agent(a)
        env.reset()
        agent.reset(SeedManager(seed).generator(f"agent:{a.label}"))
        c = w = 0.0
        while (obs := env.next_observation()) is not None:
            slate = agent.select(obs, env.slate_size)
            info = env.step(obs, slate)
            agent.update(obs, slate, info.rewards)
            if not info.is_bot:
                r = info.optimal_expected - float(info.expected_rewards.sum())
                c, w = (c + r, w) if info.is_cold_user else (c, w + r)
        regs.append((c, w))
        if a.label == "hans_gate":
            diag.setdefault("d", []).append(agent.diagnostics())
    res[a.label] = np.array(regs)
b = res["no_network"].sum(axis=1)
print(f"h={h} σ={sigma} {net} {gate_params}: ağsıza göre (%)")
for k, v in res.items():
    d = (v - res["no_network"]) / b[:, None] * 100
    print(f"  {k:10s} toplam {d.sum(axis=1).mean():+6.2f}  (tohumlar: {', '.join(f'{x:+.1f}' for x in d.sum(axis=1))})"
          f"  soğuk {d[:, 0].mean():+.2f}  profilli {d[:, 1].mean():+.2f}")
for dd in diag["d"]:
    print(f"    kapı: son={dd['gate_open_final']:.0f} açık pay={dd['gate_open_share']:.2f} "
          f"ort.fark={dd['gate_mean_diff']:+.5f} n={dd['gate_n_obs']:.0f}")
