"""Rapor üretici: results/<deney>/ -> tablolar (CSV/Markdown), karşılaştırmalar ve şekiller."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from socbandit.analysis import plots
from socbandit.analysis.prepare import prepare
from socbandit.analysis.summary import (
    best_agent,
    bot_attack_table,
    bot_contrast_table,
    bot_degradation_table,
    head_to_head_table,
    model_misspecification_table,
    network_ablation_table,
    phase_boundary_table,
    social_contribution_table,
    variant_order,
    paired_comparison,
    summary_table,
)
from socbandit.analysis.tables import to_markdown
from socbandit.experiments.store import ResultStore, slug

_SUMMARY_METRICS = ("regret_final", "regret_rate", "regret_norm", "ctr_overall", 
                    "ctr_final", "cold_auc", "one_minus_gini",
                    "ild_mean", "target_exposure")
_COMPARED_METRICS = ("regret_final", "ctr_overall", "cold_auc", "one_minus_gini")
_MAX_CONDITION_FIGURES = 12


def default_reference(experiment: str) -> str | None:
    """Deney adına göre varsayılan referans ajan (None = ortalaması en iyi ajan)."""
    if "e11a" in experiment:
        return "no_network"       # paylaşımlı LinUCB α = 4 (lojistik UCB'nin karşılaştırıldığı model)
    if any(tag in experiment for tag in ("e10", "e11b")):
        return "lin_ind"
    if any(tag in experiment for tag in ("e6", "e7", "e8", "e9")):
        return "lin_ind"          # güçlü, grafsız kullanıcı başına temel çizgi (Hafta 5d)
    if "e2" in experiment or "e5" in experiment:
        return "no_network"
    if "e3" in experiment:
        return "linucb_plain"
    if "e1" in experiment:
        return "linucb[alpha=4.0]"  # ÖNCEDEN belirlenmiş (tune.yaml)
    return None


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def _write_table(table: pd.DataFrame, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=False)
    (folder / f"{name}.md").write_text(to_markdown(table), encoding="utf-8")


def analyze_experiment(df: pd.DataFrame, experiment: str, out: Path, reference: str | None = None) -> list[Path]:
    """Tek deney için tüm çıktıları üretir; üretilen dosyaların listesini döndürür."""
    df = prepare(df)
    folder = out / experiment
    reference = reference or default_reference(experiment)
    if reference is None or reference not in set(df["agent"]):
        reference = best_agent(df)
    for metric in _SUMMARY_METRICS:
        if metric in df:
            _write_table(summary_table(df, metric), folder, f"summary_{metric}")
    has_bots = "cond_bots.ratio" in df
    metrics = [("regret_rate" if has_bots and m == "regret_final" else m) for m in _COMPARED_METRICS]
    comparisons = [paired_comparison(df, m, reference) for m in metrics if m in df]
    comparisons = [c for c in comparisons if not c.empty]
    if comparisons:
        _write_table(pd.concat(comparisons, ignore_index=True), folder, f"comparisons_vs_{slug(reference)}")

    conditions = list(dict.fromkeys(df["condition"]))
    for condition in conditions[:_MAX_CONDITION_FIGURES]:
        cond_df = df[df["condition"] == condition]
        tag = slug(condition)
        if "cum_regret" in cond_df:
            _save(plots.plot_regret_curves(cond_df, title=f"{experiment} | {condition}"), folder / f"regret__{tag}.png")
        if "cold_ctr_curve" in cond_df:
            _save(plots.plot_cold_start_curves(cond_df, title=f"{experiment} | {condition}"),
                  folder / f"cold__{tag}.png")
        if {"ctr_overall", "one_minus_gini"} <= set(cond_df.columns) and cond_df["agent"].nunique() > 2:
            _save(plots.plot_ctr_diversity_pareto(cond_df, title=f"{experiment} | {condition}"),
                  folder / f"pareto__{tag}.png")

    if "param_neighbor_weight" in df and "cond_users.homophily" in df:        # AS2
        table = network_ablation_table(df, reference)
        if not table.empty:
            _write_table(table.drop(columns=["condition"]), folder, "network_ablation")
            boundary = phase_boundary_table(table)
            if not boundary.empty:
                _write_table(boundary, folder, "phase_boundary")
            social = social_contribution_table(df, reference)
            if not social.empty:                                                 # H2e: gerçek − karıştırılmış
                _write_table(social.drop(columns=["condition"]), folder, "social_contribution")
                social = social.assign(variant=[str(a).split("[", 1)[0] + (f" λ={w}" if "=" in str(a) else "")
                                                for a, w in zip(social["agent"], social["agent"].str.extract(r"=([0-9.]+)")[0])])
                social_panels = [c for c in social.columns if c.startswith("cond_") and c != "cond_users.homophily"]
                for key, part in (social.groupby(social_panels) if social_panels else [(("all",), social)]):
                    key = key if isinstance(key, tuple) else (key,)
                    name = ", ".join(f"{c.removeprefix('cond_')}={v}" for c, v in zip(social_panels, key)) or "all"
                    fig = plots.plot_ablation_heatmap(part, "cond_users.homophily", "variant", "social",
                                                      title=f"{name}\nsosyal katkı: gerçek graf − karıştırılmış graf")
                    _save(fig, folder / f"social__{slug(name)}.png")
            challengers = ("hans_mean", "hansg_mean", "hansgemp_mean", "htheta_mean")
            for challenger in [a for a in df["agent"].unique() if str(a) in challengers]:
                duel = head_to_head_table(df, challenger, reference)
                if not duel.empty:
                    _write_table(duel.drop(columns=["condition"]), folder, f"head_to_head__{slug(challenger)}")
            order = variant_order(table)
            # homofili x ekseni; diğer tüm koşul boyutları (ağ türü, profil gürültüsü…) ayrı panel
            panels = [c for c in table.columns if c.startswith("cond_") and c != "cond_users.homophily"]
            groups = table.groupby(panels) if panels else [(("all",), table)]
            for key, part in groups:
                key = key if isinstance(key, tuple) else (key,)
                name = ", ".join(f"{c.removeprefix('cond_')}={v}" for c, v in zip(panels, key)) or "all"
                for value in [c for c in ("rel_regret", "rel_cold_auc") if c in part]:
                    fig = plots.plot_ablation_heatmap(part, "cond_users.homophily", "variant", value,
                                                      title=f"{name}\nağ destekli − {reference} ({value})",
                                                      higher_is_better=value == "rel_cold_auc", row_order=order)
                    _save(fig, folder / f"heatmap__{slug(name)}__{value}.png")
    if "cond_users.homophily" in df and "param_neighbor_weight" not in df:       # E6/E7: λ ızgarası yok
        social = social_contribution_table(df, reference)
        if not social.empty:
            _write_table(social.drop(columns=["condition"]), folder, "social_contribution")
        for challenger in [a for a in df["agent"].unique() if str(a) in ("hansg_mean", "htheta_mean")]:
            duel = head_to_head_table(df, challenger, reference)
            if not duel.empty:
                _write_table(duel.drop(columns=["condition"]), folder, f"head_to_head__{slug(challenger)}")
    if "cond_behavior.click_model" in df and df["cond_behavior.click_model"].nunique() == 2 and "regret_norm" in df:
        table = model_misspecification_table(df)                                # AS1 / H1b
        if not table.empty:
            _write_table(table, folder, "model_misspecification")
    if "cond_bots.ratio" in df and reference in set(df["agent"]):              # Hafta 5: eşleştirilmiş
        attack = bot_attack_table(df, reference)
        if not attack.empty:
            _write_table(attack.drop(columns=["condition"]), folder, "bot_attack")
        for factor, a, b in (("placement", "hub", "random"), ("behavior", "camouflage", "targeted_promotion")):
            values = set(df.get(f"cond_bots.{factor}", pd.Series(dtype=object)))
            if {a, b} <= values:
                contrast = bot_contrast_table(df, factor, a, b)
                if not contrast.empty:
                    _write_table(contrast, folder, f"bot_contrast__{factor}")
    if "cond_bots.ratio" in df:                                                # AS3
        degradation = bot_degradation_table(df)
        if not degradation.empty:
            _write_table(degradation.groupby(["agent", "ratio", "placement", "behavior"], dropna=False)
                         ["degradation"].mean().reset_index(), folder, "bot_degradation")
            _save(plots.plot_bot_robustness(degradation, title=f"{experiment}: bot dayanıklılığı"),
                  folder / "bot_robustness.png")
    return sorted(p for p in folder.rglob("*") if p.is_file())


def generate_report(results_dir: str | Path, out_dir: str | Path,
                    reference: str | None = None) -> dict[str, list[Path]]:
    """results/ altındaki her deney (manifest.json içeren klasör) için rapor üretir."""
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    store = ResultStore(results_dir)
    produced: dict[str, list[Path]] = {}
    for manifest in sorted(results_dir.glob("*/manifest.json")):
        experiment = manifest.parent.name
        df = store.load_all(experiment)
        if df.empty:
            continue
        produced[experiment] = analyze_experiment(df, experiment, out_dir, reference)
        count = len(produced[experiment])
        print(f"[{experiment}] {len(df)} koşu -> {count} dosya ({out_dir / experiment})", flush=True)
    return produced
