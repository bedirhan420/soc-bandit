"""HANS teşhisi: profil kesinken komşu ağırlığı neden sıfıra inmiyor?

Bir HANS ajanını koşturur; ufuk boyunca 4 noktada, her kullanıcı için ölçer:
  λ_u (komşu payı), ||z − p||² (HANS ve komşusuz HANS kestiriminin gerçek ilgiye uzaklığı),
  profil grubuna göre (profili olan / soğuk). Ayrıca havuz kestirimleri (σ², τ², V0, C, V_N).
Kullanım: python hans_diag.py h sigma network seed
"""
import copy
import sys

import numpy as np

from socbandit.bootstrap import load_plugins
from socbandit.config import AgentConfig, load_config, set_by_path
from socbandit.core.seeding import SeedManager
from socbandit.experiments.loop import SimulationLoop
from socbandit.experiments.compose import build_agent, build_env
from socbandit.features.hans import HANSRepresentation

load_plugins()
h, sigma, net, seed = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
variant = sys.argv[5] if len(sys.argv) > 5 else "v1"
cfg = copy.deepcopy(load_config("configs/e2c_hans.yaml"))
for k, v in {"users.homophily": h, "users.profile_noise_sd": sigma, "network.kind": net}.items():
    set_by_path(cfg.env, k, v)
env = build_env(cfg, seed)
params = {"alpha": 4.0} if variant == "v1" else {"alpha": 4.0, "neighbor_source": "self"}
agent = build_agent(AgentConfig("hans_linucb", "hans", params))
rep = agent.builder.representation
truth = env._pop.truth.interests
cold = env._pop.cold_mask
checkpoints = {int(env.horizon * f) for f in (0.1, 0.25, 0.5, 1.0)}
rows = []


class Probe(SimulationLoop):
    def run(self, agent_rng):
        self.env.reset()
        self.agent.reset(agent_rng)
        t = 0
        while (obs := self.env.next_observation()) is not None:
            slate = self.agent.select(obs, self.env.slate_size)
            info = self.env.step(obs, slate)
            self.agent.update(obs, slate, info.rewards)
            t += 1
            if t in checkpoints:
                probe(t)


def probe(t):
    state = env._state
    selfrep = HANSRepresentation(use_neighbors=False)
    lam, err_h, err_s = [], [], []
    for u in range(state.n_users):
        z, l = rep._estimate(u, state)
        zs, _ = selfrep._estimate(u, state)
        lam.append(l)
        err_h.append(float(np.sum((z - truth[u]) ** 2)))
        err_s.append(float(np.sum((zs - truth[u]) ** 2)))
    lam, err_h, err_s = map(np.array, (lam, err_h, err_s))
    st = rep._stats
    for grp, mask in (("profilli", ~cold), ("soğuk", cold)):
        rows.append((t, grp, lam[mask].mean(), err_s[mask].mean(), err_h[mask].mean()))
    # Gerçek ilgilerden (gözlenemez) aynı büyüklükler: C_true = E[(p_u − p̄)·(p̄_N − p̄)], β_true = C_true / Var(p̄_N)
    pbar = truth.mean(axis=0)
    ct, vt = [], []
    for u in range(state.n_users):
        nbrs = [int(v) for v in state.neighbors(u)]
        if not nbrs:
            continue
        pn = truth[nbrs].mean(axis=0) - pbar
        ct.append(float((truth[u] - pbar) @ pn))
        vt.append(float(pn @ pn))
    rows.append((t, "havuz", st.sigma2, st.tau2, st.v0, st.cov, st.var_n, np.mean(ct), np.mean(ct) / np.mean(vt)))


Probe(env, agent, []).run(SeedManager(seed).generator("agent:hans"))
print(f"h={h} σ={sigma} {net} tohum={seed} sürüm={variant}  (gerçek E||p−profil||² profillilerde = "
      f"{np.mean(np.sum((env._pop.profiles[~cold] - truth[~cold]) ** 2, axis=1)):.4f})")
for r in rows:
    if r[1] == "havuz":
        print(f"  t={r[0]:6d} havuz: σ²={r[2]:.3f} τ²={r[3]:.4f} V0={r[4]:.4f} C={r[5]:.4f} V_N={r[6]:.4f} "
              f"β̂={r[5] / r[6]:.2f} | gerçek: C={r[7]:.4f} β={r[8]:.2f}")
    else:
        print(f"  t={r[0]:6d} {r[1]:8s} λ={r[2]:.3f}  hata(komşusuz)={r[3]:.4f}  hata(HANS)={r[4]:.4f}  "
              f"fark={r[4] - r[3]:+.4f}")
