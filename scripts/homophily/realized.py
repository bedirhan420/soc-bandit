"""Gerçekleşen homofili: ayarlanan h'nin ağda ölçülen karşılığı (simülasyon yok, yalnız nüfus üretimi).

Kullanım: python scripts/homophily/realized.py [--seeds 0-29] [--out results/report/realized_homophily.csv]
E2a, E9 (SNAP) ve E10a–c dünyaları, homofiliyi etkileyen her koşul için aynı tohumlarla üretilir.
Ölçüler (users/interests.py::measure_homophily):
  gap                 komşu çiftlerin merkezlenmiş kosinüs benzerliği − rastgele çiftlerinki
  interest_corr       kenar uçları arasındaki konu ilgisi Pearson korelasyonu (konular üzerinden ortalama)
  topic_assortativity baskın konuya göre Newman kategorik asortatifliği
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from socbandit.bootstrap import load_plugins
from socbandit.config import load_config
from socbandit.core.seeding import SeedManager
from socbandit.environment.builder import EnvironmentBuilder
from socbandit.experiments.runner import expand_conditions


_IRRELEVANT = ("users.profile_noise_sd", "users.cold_start_fraction", "behavior.", "bots.")


def measure(config: str, seeds: list[int]) -> pd.DataFrame:
    cfg = load_config(config)
    rows, done = [], set()
    for assignment, ccfg in expand_conditions(cfg):
        key = tuple((k, str(v)) for k, v in assignment.items() if not k.startswith(_IRRELEVANT))
        if key in done:                      # gürültü, soğuk oranı, tıklama modeli homofiliyi değiştirmez
            continue
        done.add(key)
        for seed in seeds:
            builder = EnvironmentBuilder(ccfg.env, SeedManager(seed), ccfg.rounds_per_user, ccfg.slate_size)
            meta = builder.build_population().meta
            rows.append({"config": Path(config).stem, "network": ccfg.env.network.kind,
                         "n_users": ccfg.env.network.n_users,
                         "net_params": ",".join(f"{k}={v}" for k, v in sorted(ccfg.env.network.params.items())),
                         "h": ccfg.env.users.homophily, "seed": seed, **meta})
    return pd.DataFrame(rows)


def main() -> None:
    load_plugins()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--out", default="results/report/realized_homophily.csv")
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    configs = ["configs/e2a_phase_diagram.yaml", "configs/e9_snap_friend_htheta.yaml", "configs/e10a_size.yaml",
               "configs/e10b_density_ba.yaml", "configs/e10c_density_ws.yaml"]
    df = pd.concat([measure(c, seeds) for c in configs])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_name(out.stem + "_raw.csv"), index=False)
    cols = ["gap", "interest_corr", "topic_assortativity", "avg_clustering", "mean_degree"]
    keys = ["config", "network", "n_users", "net_params", "h"]
    summary = df.groupby(keys)[cols].agg(["mean", "std"]).round(3)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        print(df.groupby(keys)[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
