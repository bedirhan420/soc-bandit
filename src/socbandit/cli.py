"""Komut satırı: socbandit run|tune|analyze|describe-network."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from socbandit.analysis.report import generate_report
from socbandit.bootstrap import load_plugins
from socbandit.config import load_config
from socbandit.core.seeding import SeedManager
from socbandit.environment.builder import EnvironmentBuilder
from socbandit.experiments.runner import ExperimentRunner
from socbandit.experiments.store import ResultStore
from socbandit.experiments.tuning import tune_agent


def _cmd_tune(config: Path) -> None:
    cfg = load_config(config)
    results = {}
    for agent in cfg.agents:
        if not agent.grid:
            continue
        outcome = tune_agent(cfg, agent, cfg.tuning_seeds)
        results[agent.label or agent.name] = outcome
        print(f"\n{agent.label or agent.name}  (hedef: {outcome['objective']}, {len(cfg.tuning_seeds)} ayar tohumu)")
        for row in outcome["table"]:
            mark = "  <- en iyi" if row is outcome["best"] else ""
            print(f"  {row['label']:<40} {row['mean']:10.2f} ± {row['sd']:.2f}{mark}")
    target = Path(cfg.output_dir) / "tuning" / f"{cfg.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nKaydedildi: {target}")


def _cmd_describe(config: Path) -> None:
    load_plugins()
    cfg = load_config(config)
    builder = EnvironmentBuilder(cfg.env, SeedManager(cfg.seeds[0]), cfg.rounds_per_user, cfg.slate_size)
    for key, value in builder.build_population().meta.items():
        print(f"{key:<22} {value:.4f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="socbandit")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Bir deney YAML'ını çalıştır (kesilirse kaldığı yerden devam eder)")
    run.add_argument("config", type=Path)
    run.add_argument("--jobs", type=int, default=1)

    tune = sub.add_parser("tune", help="Ajan hiperparametre ayarı (ayrık tohumlar)")
    tune.add_argument("config", type=Path)

    analyze = sub.add_parser("analyze", help="Sonuçlardan tablo/grafik üret")
    analyze.add_argument("results", type=Path)
    analyze.add_argument("--out", type=Path, default=Path("results/report"))
    analyze.add_argument("--reference", default=None, help="Karşılaştırma referansı (ajan etiketi)")

    net = sub.add_parser("describe-network", help="Ağ ve homofili özeti yazdır")
    net.add_argument("config", type=Path)

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = load_config(args.config)
        ExperimentRunner(cfg, ResultStore(cfg.output_dir), n_jobs=args.jobs).run()
    elif args.command == "tune":
        _cmd_tune(args.config)
    elif args.command == "describe-network":
        _cmd_describe(args.config)
    elif args.command == "analyze":
        generate_report(args.results, args.out, args.reference)


if __name__ == "__main__":
    main()
