"""Komut satırı: socbandit run|tune|analyze|describe-network."""
from __future__ import annotations

import argparse
from pathlib import Path

from socbandit.config import load_config
from socbandit.experiments.runner import ExperimentRunner
from socbandit.experiments.store import ResultStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="socbandit")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Bir deney YAML'ını çalıştır")
    run.add_argument("config", type=Path)
    run.add_argument("--jobs", type=int, default=1)

    tune = sub.add_parser("tune", help="Ajan hiperparametre ayarı (ayrık tohumlar)")
    tune.add_argument("config", type=Path)

    analyze = sub.add_parser("analyze", help="Sonuçlardan tablo/grafik üret")
    analyze.add_argument("results", type=Path)
    analyze.add_argument("--out", type=Path, default=Path("results/report"))

    net = sub.add_parser("describe-network", help="Ağ ve homofili özeti yazdır")
    net.add_argument("config", type=Path)

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = load_config(args.config)
        ExperimentRunner(cfg, ResultStore(cfg.output_dir), n_jobs=args.jobs).run()
    else:
        raise NotImplementedError(f"'{args.command}' komutu planlanan haftada eklenecek")


if __name__ == "__main__":
    main()
