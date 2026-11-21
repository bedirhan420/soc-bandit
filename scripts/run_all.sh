#!/usr/bin/env bash
# Tüm deneyleri sırayla çalıştırır (checkpoint'li: tamamlanan koşullar atlanır).
set -euo pipefail
for cfg in e0_sanity e1_baselines e2_network_ablation e3_bot_robustness e4_diversity; do
  socbandit run "configs/${cfg}.yaml" --jobs "${JOBS:-4}"
done
socbandit analyze results/ --out results/report
