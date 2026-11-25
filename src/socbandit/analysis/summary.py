"""Özet tabloları ve eşleştirilmiş karşılaştırmalar (Wilcoxon + Holm + etki büyüklüğü)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socbandit.analysis.stats import bootstrap_ci, cliffs_delta, cohens_dz, holm_adjust, mean_ci, paired_wilcoxon


def summary_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """(koşul, ajan) başına ortalama, SD ve %95 t-güven aralığı (tohumlar arası)."""
    rows = []
    for (condition, agent), group in df.groupby(["condition", "agent"], sort=False):
        values = group[metric].to_numpy(dtype=float)
        mean, low, high = mean_ci(values)
        rows.append({"condition": condition, "agent": agent, "n": values.size, "mean": mean,
                     "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def paired_comparison(df: pd.DataFrame, metric: str, reference: str) -> pd.DataFrame:
    """Her koşulda her ajanı `reference` ajanla AYNI tohumlar üzerinden eşleştirerek karşılaştırır.

    Çıktı: ortalama fark, göreli fark, bootstrap GA, Wilcoxon p, Holm-düzeltmeli p (tüm tablo = bir aile),
    d_z ve Cliff's δ. Fark = ajan − referans (regret için negatif = daha iyi).
    """
    rows = []
    for condition, cond_df in df.groupby("condition", sort=False):
        ref = cond_df[cond_df["agent"] == reference].set_index("seed")[metric]
        for agent, group in cond_df.groupby("agent", sort=False):
            if agent == reference:
                continue
            values = group.set_index("seed")[metric]
            seeds = ref.index.intersection(values.index).sort_values()
            if len(seeds) < 2:
                continue
            a, b = values.loc[seeds].to_numpy(dtype=float), ref.loc[seeds].to_numpy(dtype=float)
            low, high = bootstrap_ci(a - b)
            rows.append({
                "condition": condition, "agent": agent, "reference": reference, "metric": metric, "n": len(seeds),
                "mean_agent": float(a.mean()), "mean_reference": float(b.mean()), "mean_diff": float((a - b).mean()),
                "rel_diff": float((a - b).mean() / b.mean()) if b.mean() != 0 else float("nan"),
                "diff_ci_low": low, "diff_ci_high": high, "p_value": paired_wilcoxon(a, b),
                "d_z": cohens_dz(a, b), "cliffs_delta": cliffs_delta(a, b),
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_holm"] = holm_adjust(result["p_value"].to_numpy(dtype=float))
    return result


def model_misspecification_table(df: pd.DataFrame, metric: str = "regret_norm") -> pd.DataFrame:
    """AS1/H1b: her ajanın sigmoid ve doğrusal tıklama modelindeki normalize regret farkı (AYNI tohum, eşleştirilmiş).

    Fark = sigmoid − doğrusal; pozitif = model sapması ajanı kötüleştiriyor. Normalizasyon (rastgeleye oran) gerekli,
    çünkü iki ortamın mutlak regret ölçekleri farklıdır.
    """
    column = "cond_behavior.click_model"
    others = [c for c in df.columns if c.startswith("cond_") and c != column]
    rows = []
    for keys, group in df[df["agent"] != "random"].groupby(["agent", *others], sort=False, dropna=False):
        values = {model: g.set_index("seed")[metric] for model, g in group.groupby(column)}
        if not {"linear", "sigmoid"} <= set(values):
            continue
        seeds = values["linear"].index.intersection(values["sigmoid"].index).sort_values()
        lin, sig = values["linear"].loc[seeds].to_numpy(dtype=float), values["sigmoid"].loc[seeds].to_numpy(dtype=float)
        low, high = bootstrap_ci(sig - lin)
        rows.append({**dict(zip(["agent", *others], keys, strict=True)), "n": len(seeds), 
                     "mean_linear": float(lin.mean()),
                     "mean_sigmoid": float(sig.mean()), "mean_diff": float((sig - lin).mean()),
                     "diff_ci_low": low, "diff_ci_high": high, "p_value": paired_wilcoxon(sig, lin),
                     "d_z": cohens_dz(sig, lin)})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_holm"] = holm_adjust(result["p_value"].to_numpy(dtype=float))
    return result


def best_agent(df: pd.DataFrame, metric: str = "regret_final", lower_is_better: bool = True) -> str:
    """Tüm koşullar üzerinden ortalaması en iyi ajan etiketi (referans seçimi için)."""
    means = df.groupby("agent")[metric].mean()
    return str(means.idxmin() if lower_is_better else means.idxmax())


def network_ablation_table(df: pd.DataFrame, reference: str) -> pd.DataFrame:
    """AS2: ağ destekli ajanların ağsız referansa göre GÖRELİ regret ve soğuk-AUC değişimi.

    Her (koşul × ajan) için bir satır. `variant` ısı haritasının satır etiketidir: sabit ağırlıklı
    ajanlarda "λ=0.25" gibi, λ'sı olmayanlarda (blok birleştirme, HANS…) ajan etiketi.
    """
    rows = []
    has_weight = "param_neighbor_weight" in df
    for condition, cond_df in df.groupby("condition", sort=False):
        ref = cond_df[cond_df["agent"] == reference]
        if ref.empty:
            continue
        for agent, group in cond_df.groupby("agent", sort=False):
            if agent == reference:
                continue
            weight = float(group["param_neighbor_weight"].iloc[0]) if has_weight else float("nan")
            base = str(agent).split("[", 1)[0]
            row = {"condition": condition, "agent": agent, "neighbor_weight": weight,
                   # λ'lı ajanlarda etiket = taban ad + λ: aynı λ ile koşulan iki ajan (ör. gerçek graf ve
                   # karıştırılmış graf kontrolü) aynı satıra düşüp ortalanmasın.
                   "variant": f"{base} λ={weight:g}" if weight == weight else str(agent),
                   "n_seeds": int(group["seed"].nunique()) if "seed" in group else len(group),
                   "rel_regret": float(group["regret_final"].mean() / ref["regret_final"].mean() - 1.0)}
            if "cold_auc" in group:
                row["rel_cold_auc"] = float(group["cold_auc"].mean() / ref["cold_auc"].mean() - 1.0)
            for column in group.columns:
                if column.startswith("cond_"):
                    row[column] = group[column].iloc[0]
            rows.append(row)
    return pd.DataFrame(rows)


def variant_order(table: pd.DataFrame, controls: tuple[str, ...] = ("shuffled",)) -> list[str]:
    """Isı haritası satır sırası: asıl ajanlar (λ'lılar artan λ ile, sonra λ'sızlar), en altta kontroller."""
    def key(row: pd.Series) -> tuple[int, int, float, int]:
        is_control = any(c in str(row["agent"]) for c in controls)
        weight = row["neighbor_weight"]
        return (int(is_control), int(weight != weight), weight if weight == weight else 0.0, row.name)
    rows = table.drop_duplicates("variant")
    ordered = sorted((r for _, r in rows.iterrows()), key=key)
    return [str(r["variant"]) for r in ordered]


def phase_boundary_table(table: pd.DataFrame, value: str = "rel_regret",
                         exclude: tuple[str, ...] = ("shuffled",)) -> pd.DataFrame:
    """AS2 faz sınırı: her panelde (homofili dışındaki koşul boyutları) ve her homofilide en iyi varyant.

    `boundary_h`: en iyi varyantın ağsızdan daha düşük pişmanlık verdiği (value < 0) EN DÜŞÜK homofili;
    hiçbir homofilide geçemiyorsa NaN. H2b bu sütunun profil gürültüsüyle nasıl kaydığına bakar.
    Adında `exclude` geçen varyantlar (karıştırılmış graf kontrolleri) "en iyi" seçiminde yer almaz.
    """
    if table.empty or "cond_users.homophily" not in table:
        return pd.DataFrame()
    if exclude:
        names = table["agent"] if "agent" in table else table["variant"]
        table = table[~names.astype(str).str.contains("|".join(exclude))]
    panels = [c for c in table.columns if c.startswith("cond_") and c != "cond_users.homophily"]
    rows = []
    for key, part in (table.groupby(panels) if panels else [((), table)]):
        key = key if isinstance(key, tuple) else (key,)
        base = dict(zip(panels, key))
        boundary = float("nan")
        for h, cell in part.groupby("cond_users.homophily"):
            best = cell.loc[cell[value].idxmin()]
            rows.append({**base, "homophily": float(h), "best_variant": best["variant"],
                         f"best_{value}": float(best[value]), "any_gain": bool(best[value] < 0)})
            if best[value] < 0 and boundary != boundary:
                boundary = float(h)
        for row in rows[-part["cond_users.homophily"].nunique():]:
            row["boundary_h"] = boundary
    return pd.DataFrame(rows)


def bot_degradation_table(df: pd.DataFrame, metric: str = "regret_rate") -> pd.DataFrame:
    """AS3: her ajanın bot yokken (ratio=0) AYNI tohumdaki değerine göre göreli bozulması (eşleştirilmiş).

    Varsayılan ölçüt TUR BAŞI pişmanlıktır: kümülatif regret, bot oranı arttıkça gerçek tur azaldığı için
    kendiliğinden küçülür ve sahte bir "iyileşme" gösterirdi.
    """
    base = df[df["cond_bots.ratio"] == 0.0].set_index(["agent", "seed"])[metric]

    def label(run: pd.Series, column: str) -> str:
        value = run.get(column)
        return "–" if value is None or (isinstance(value, float) and value != value) else str(value)

    rows = []
    for _, run in df[df["cond_bots.ratio"] > 0.0].iterrows():
        key = (run["agent"], run["seed"])
        if key in base.index and base.loc[key] != 0:
            rows.append({"condition": run["condition"], "agent": run["agent"], "seed": run["seed"],
                         "ratio": run["cond_bots.ratio"], "placement": label(run, "cond_bots.placement"),
                         "behavior": label(run, "cond_bots.behavior"),
                         "degradation": run[metric] / base.loc[key] - 1.0})
    return pd.DataFrame(rows)


def pareto_front(points: np.ndarray) -> np.ndarray:
    """(x, y) noktaları içinde HER İKİSİNİ de maksimize eden baskın olmayan noktaların indeksleri."""
    keep = []
    for i, (x, y) in enumerate(points):
        dominated = any((px >= x and py >= y) and (px > x or py > y) for j, (px, py) in enumerate(points) if j != i)
        if not dominated:
            keep.append(i)
    return np.array(sorted(keep, key=lambda i: points[i][0]), dtype=int)
