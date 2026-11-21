"""Sigmoid tıklama modelini kalibre eder: hedef rastgele-CTR ≈ 0.10–0.15, oracle-CTR ≈ 0.40–0.60.

Kullanım: python scripts/calibrate_click_model.py configs/base.yaml
Ortamı koşturmadan, gerçek olasılık dağılımından hesaplar. Sonuç raporda 'ortam kalibrasyonu' tablosudur.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socbandit.bootstrap import load_plugins  # noqa: E402
from socbandit.behavior.click_models import SigmoidClickModel  # noqa: E402
from socbandit.config import load_config  # noqa: E402
from socbandit.core.seeding import SeedManager  # noqa: E402
from socbandit.environment.builder import EnvironmentBuilder  # noqa: E402


def main(config_path: str) -> None:
    load_plugins()
    cfg = load_config(config_path)
    rows = []
    for seed in range(3):
        b = EnvironmentBuilder(cfg.env, SeedManager(seed), cfg.rounds_per_user, cfg.slate_size)
        pop, cat = b.build_population(), b.build_catalog()
        rows.append((pop.truth.interests, cat.vectors))
    k = cfg.slate_size
    print(f"{'alpha':>6} {'tau':>5} | {'random CTR':>10} {'oracle CTR':>10} {'oracle/random':>13}")
    for alpha in (8.0, 12.0, 16.0, 20.0):
        for tau in (0.80, 0.85, 0.90, 0.95):
            model = SigmoidClickModel(alpha, tau)
            rnd, orc = [], []
            for interests, items in rows:
                p = np.array([model.prob(u, items) for u in interests])
                rnd.append(p.mean())
                orc.append(np.sort(p, axis=1)[:, -k:].mean())
            r, o = float(np.mean(rnd)), float(np.mean(orc))
            flag = "  <- hedef" if 0.10 <= r <= 0.15 and 0.40 <= o <= 0.60 else ""
            print(f"{alpha:6.1f} {tau:5.2f} | {r:10.3f} {o:10.3f} {o / max(r, 1e-9):13.2f}{flag}")


if __name__ == "__main__":
    main(sys.argv[1])
