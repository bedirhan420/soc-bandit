"""Özet tabloları ve eşleştirilmiş karşılaştırmalar (Wilcoxon + Holm + etki büyüklüğü)."""
from __future__ import annotations

from typing import Any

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


def social_contribution_table(df: pd.DataFrame, reference: str, metric: str = "regret_final",
                              control_tag: str = "_shuffled", real_tag: str = "_mean") -> pd.DataFrame:
    """H2e: grafın SOSYAL katkısı = gerçek graf ajanı − karıştırılmış graf kontrolü (aynı tohum, eşleştirilmiş).

    Eşleştirme adla yapılır: `block_shuffled` ↔ `block_mean`, `net_shuffled[neighbor_weight=w]` ↔
    `net_mean[neighbor_weight=w]`. `social` = ortalama (gerçek − kontrol) / ortalama referans; yani ağsız
    referansın yüzdesi olarak, rel_regret ile aynı ölçekte (negatif = arkadaşlık yapısı pişmanlığı azaltıyor).
    p değerleri tüm tablo tek aile kabul edilerek Holm ile düzeltilir.
    """
    rows = []
    for condition, cond_df in df.groupby("condition", sort=False):
        ref = cond_df[cond_df["agent"] == reference].set_index("seed")[metric]
        if ref.empty:
            continue
        for control in [a for a in cond_df["agent"].unique() if control_tag in str(a)]:
            real = str(control).replace(control_tag, real_tag)
            a = cond_df[cond_df["agent"] == real].set_index("seed")[metric]
            b = cond_df[cond_df["agent"] == control].set_index("seed")[metric]
            seeds = a.index.intersection(b.index).intersection(ref.index).sort_values()
            if len(seeds) < 2:
                continue
            x, y, r = (s.loc[seeds].to_numpy(dtype=float) for s in (a, b, ref))
            scale = float(r.mean())
            low, high = bootstrap_ci((x - y) / scale)
            row = {"condition": condition, "agent": real, "control": control, "n": len(seeds),
                   "rel_real": float(x.mean() / scale - 1.0), "rel_control": float(y.mean() / scale - 1.0),
                   "social": float((x - y).mean() / scale), "social_ci_low": low, "social_ci_high": high,
                   "p_value": paired_wilcoxon(x, y), "d_z": cohens_dz(x, y)}
            for column in cond_df.columns:
                if column.startswith("cond_"):
                    row[column] = cond_df[column].iloc[0]
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_adjust(out["p_value"].to_numpy(dtype=float))
    return out


def head_to_head_table(df: pd.DataFrame, challenger: str, reference: str, metric: str = "regret_final",
                       exclude: tuple[str, ...] = ("shuffled",)) -> pd.DataFrame:
    """HANS (ya da başka bir yöntem) her rakibe karşı, her koşulda, tohum eşleştirmeli.

    `diff` = ortalama (challenger − rakip) / ortalama referans: ağsız referansın yüzdesi olarak
    (negatif = challenger daha iyi). Ayrıca her koşulun EN İYİ rakibi (ortalamaya göre; seçim aynı veriden
    yapıldığı için rakibe iyimser) `best_opponent=True` ile işaretlenir. p değerleri tablo boyunca Holm.
    Adında `exclude` geçen ajanlar (kontroller) rakip sayılmaz.
    """
    rows = []
    for condition, cond_df in df.groupby("condition", sort=False):
        ref = cond_df[cond_df["agent"] == reference].set_index("seed")[metric]
        own = cond_df[cond_df["agent"] == challenger].set_index("seed")[metric]
        if ref.empty or own.empty:
            continue
        opponents = [a for a in cond_df["agent"].unique()
                     if a != challenger and not any(e in str(a) for e in exclude)]
        means = {a: float(cond_df.loc[cond_df["agent"] == a, metric].mean()) for a in opponents}
        best = min(means, key=means.__getitem__) if means else None
        for opponent in opponents:
            other = cond_df[cond_df["agent"] == opponent].set_index("seed")[metric]
            seeds = own.index.intersection(other.index).intersection(ref.index).sort_values()
            if len(seeds) < 2:
                continue
            x, y, r = (s.loc[seeds].to_numpy(dtype=float) for s in (own, other, ref))
            scale = float(r.mean())
            low, high = bootstrap_ci((x - y) / scale)
            row = {"condition": condition, "challenger": challenger, "opponent": opponent,
                   "best_opponent": opponent == best, "n": len(seeds),
                   "diff": float((x - y).mean() / scale), "diff_ci_low": low, "diff_ci_high": high,
                   "p_value": paired_wilcoxon(x, y), "d_z": cohens_dz(x, y)}
            for column in cond_df.columns:
                if column.startswith("cond_"):
                    row[column] = cond_df[column].iloc[0]
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_adjust(out["p_value"].to_numpy(dtype=float))
        out["verdict"] = np.select([(out["p_holm"] < 0.05) & (out["diff"] < 0),
                                    (out["p_holm"] < 0.05) & (out["diff"] > 0)], ["kazanır", "kaybeder"], "fark yok")
    return out


def bot_degradation_table(df: pd.DataFrame, metric: str = "regret_rate") -> pd.DataFrame:
    """AS3: her ajanın bot yokken (ratio=0) AYNI tohum ve AYNI bot-dışı koşuldaki değerine göre göreli bozulması.

    Varsayılan ölçüt TUR BAŞI pişmanlıktır: kümülatif regret, bot oranı arttıkça gerçek tur azaldığı için
    kendiliğinden küçülür ve sahte bir "iyileşme" gösterirdi. Eşleştirme `bot_degradation_long` ile yapılır
    (homofili gibi başka koşul boyutları varken de doğru temel değeri bulur).
    """
    attacked = bot_degradation_long(df, metric)

    def label(column: str) -> pd.Series:
        if column not in attacked:
            return pd.Series("–", index=attacked.index)
        return attacked[column].map(lambda v: "–" if v is None or (isinstance(v, float) and v != v) else str(v))

    out = pd.DataFrame({"condition": attacked["condition"], "agent": attacked["agent"], "seed": attacked["seed"],
                        "ratio": attacked["cond_bots.ratio"], "placement": label("cond_bots.placement"),
                        "behavior": label("cond_bots.behavior"), "degradation": attacked["degradation"]})
    return out.dropna(subset=["degradation"]).reset_index(drop=True)


def bot_degradation_long(df: pd.DataFrame, metric: str = "regret_rate") -> pd.DataFrame:
    """Saldırılı her koşu için bozulma = ölçüt / (aynı ajan, tohum ve bot-dışı koşulda ratio=0) − 1.

    `target_lift` = hedef içeriğin gösterilme payındaki artış (varsa). Bot dışındaki koşul boyutları eşleştirilir.
    """
    bot_cols = [c for c in df.columns if c.startswith("cond_bots.")]
    key_cols = [c for c in df.columns if c.startswith("cond_") and c not in bot_cols] + ["agent", "seed"]
    clean = df[df["cond_bots.ratio"] == 0.0]
    attacked = df[df["cond_bots.ratio"] > 0.0].copy()
    keys = pd.MultiIndex.from_frame(attacked[key_cols])
    base = clean.groupby(key_cols)[metric].mean()
    attacked["degradation"] = attacked[metric].to_numpy() / base.reindex(keys).to_numpy() - 1.0
    if "target_exposure" in df:
        base_t = clean.groupby(key_cols)["target_exposure"].mean()
        attacked["target_lift"] = attacked["target_exposure"].to_numpy() - base_t.reindex(keys).to_numpy()
    return attacked


def bot_attack_table(df: pd.DataFrame, reference: str, metric: str = "regret_rate") -> pd.DataFrame:
    """AS3 / Hafta 5: saldırının her ajana etkisi (koşul × ajan).

    Satır başına ortalama bozulma (+ bootstrap GA), hedef payı artışı ve ajanın bozulmasının referansınkinden
    farkı (eşleştirilmiş Wilcoxon, tablo boyunca Holm): pozitif fark = ajan saldırıdan referanstan DAHA ÇOK etkileniyor.
    """
    attacked = bot_degradation_long(df, metric)
    rows = []
    for condition, cond_df in attacked.groupby("condition", sort=False):
        ref = cond_df[cond_df["agent"] == reference].set_index("seed")["degradation"]
        for agent, a_df in cond_df.groupby("agent", sort=False):
            d = a_df.set_index("seed")["degradation"].dropna()
            if d.empty:
                continue
            low, high = bootstrap_ci(d.to_numpy(dtype=float))
            row = {"condition": condition, "agent": agent, "n": len(d), "degradation": float(d.mean()),
                   "ci_low": low, "ci_high": high,
                   "target_lift": float(a_df["target_lift"].mean()) if "target_lift" in a_df else float("nan"),
                   "diff_vs_ref": float("nan"), "p_value": float("nan")}
            seeds = d.index.intersection(ref.index)
            if agent != reference and len(seeds) >= 2:
                x, y = d.loc[seeds].to_numpy(dtype=float), ref.loc[seeds].to_numpy(dtype=float)
                row.update({"diff_vs_ref": float((x - y).mean()), "p_value": paired_wilcoxon(x, y)})
            for column in cond_df.columns:
                if column.startswith("cond_"):
                    row[column] = cond_df[column].iloc[0]
            rows.append(row)
    return _holm_column(pd.DataFrame(rows))


def bot_contrast_table(df: pd.DataFrame, factor: str, level_a: Any, level_b: Any,
                       metric: str = "regret_rate") -> pd.DataFrame:
    """Aynı ajanın bozulması, bir bot boyutunun iki düzeyi arasında (ör. hub − random, camouflage − targeted).

    Diğer bütün koşul boyutları ve tohum eşleştirilir; fark = bozulma(level_a) − bozulma(level_b),
    eşleştirilmiş Wilcoxon, tablo boyunca Holm. Pozitif = level_a daha zararlı.
    """
    attacked = bot_degradation_long(df, metric)
    col = f"cond_bots.{factor}"
    group_cols = [c for c in attacked.columns if c.startswith("cond_") and c != col] + ["agent"]
    rows = []
    for key, g in attacked.groupby(group_cols, sort=False):
        a = g[g[col] == level_a].set_index("seed")["degradation"].dropna()
        b = g[g[col] == level_b].set_index("seed")["degradation"].dropna()
        seeds = a.index.intersection(b.index)
        if len(seeds) < 2:
            continue
        x, y = a.loc[seeds].to_numpy(dtype=float), b.loc[seeds].to_numpy(dtype=float)
        low, high = bootstrap_ci(x - y)
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,), strict=True))
        row.update({"factor": factor, "a": level_a, "b": level_b, "n": len(seeds), "diff": float((x - y).mean()),
                    "ci_low": low, "ci_high": high, "p_value": paired_wilcoxon(x, y)})
        rows.append(row)
    return _holm_column(pd.DataFrame(rows))


def _holm_column(out: pd.DataFrame) -> pd.DataFrame:
    if not out.empty and "p_value" in out:
        mask = out["p_value"].notna()
        out["p_holm"] = np.nan
        if mask.any():
            out.loc[mask, "p_holm"] = holm_adjust(out.loc[mask, "p_value"].to_numpy(dtype=float))
    return out


def pareto_front(points: np.ndarray) -> np.ndarray:
    """(x, y) noktaları içinde HER İKİSİNİ de maksimize eden baskın olmayan noktaların indeksleri."""
    keep = []
    for i, (x, y) in enumerate(points):
        dominated = any((px >= x and py >= y) and (px > x or py > y) for j, (px, py) in enumerate(points) if j != i)
        if not dominated:
            keep.append(i)
    return np.array(sorted(keep, key=lambda i: points[i][0]), dtype=int)
