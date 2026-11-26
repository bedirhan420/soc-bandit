# λ* için örnek toplama: ağsız LinUCB koşusu boyunca (her 4. turda) z_self, z_N ve gerçek ilgi p kaydedilir.
# Ayrıca eski MSE momentlerini (A, B, C) tek satır CSV olarak yazar.
# Kullanım: python scripts/lambda_star/moments.py <h> <ağ> <σ> <tohum>   (çıktı: scripts/lambda_star/pairs/*.npz)
import os; os.makedirs("scripts/lambda_star/pairs", exist_ok=True)
import sys, copy, numpy as np
from socbandit.bootstrap import load_plugins; load_plugins()
from socbandit.config import load_config, set_by_path
from socbandit.environment.builder import EnvironmentBuilder
from socbandit.core.seeding import SeedManager
from socbandit.core.registries import AGENTS
from socbandit.features.representations import SelfRepresentation
from socbandit.features.smoothers import NeighborMeanSmoother
h, net, s, seed = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
cfg = copy.deepcopy(load_config("configs/e2a_phase_diagram.yaml"))
for k, v in {"users.homophily": h, "network.kind": net, "users.profile_noise_sd": s}.items(): set_by_path(cfg.env, k, v)
sm = SeedManager(seed)
from socbandit.experiments.compose import build_env
env = build_env(cfg, seed)
agent = AGENTS.create("linucb", alpha=4.0)
env.reset(); agent.reset(sm.generator("agent:no_network"))
selfrep, nb = SelfRepresentation(), NeighborMeanSmoother()
A = B = C = 0.0; m = 0; ZS=[]; ZN=[]; PP=[]; UU=[]
lams = np.linspace(0, 1, 21); mse = np.zeros_like(lams)
while (obs := env.next_observation()) is not None:
    u = obs.user_id; st = env._state
    p = np.asarray(env._pop.truth.interests[u], float); p = p / p.sum()
    es = selfrep.represent(u, st) - p; en = nb.smooth(u, st) - p
    if m % 4 == 0: ZS.append(es + p); ZN.append(en + p); PP.append(p); UU.append(u)
    A += es @ es; B += en @ en; C += es @ en; m += 1
    slate = agent.select(obs, env.slate_size); info = env.step(obs, slate); agent.update(obs, slate, info.rewards)
A, B, C = A / m, B / m, C / m
lam = (A - C) / (A + B - 2 * C)
np.savez_compressed(f"scripts/lambda_star/pairs/{h}_{net}_{s}_{seed}.npz", zs=np.array(ZS), zn=np.array(ZN), p=np.array(PP), u=np.array(UU), V=env._catalog.vectors)
print(f"{h},{net},{s},{seed},{A:.5f},{B:.5f},{C:.5f},{min(max(lam,0),1):.4f}")
