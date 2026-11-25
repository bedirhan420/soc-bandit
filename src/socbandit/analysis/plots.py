"""Rapor grafikleri (matplotlib nesne API'si; pyplot/arka uç gerektirmez). Her fonksiyon Figure döndürür."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

from socbandit.analysis.prepare import curve_matrix
from socbandit.analysis.summary import pareto_front


def _band(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tohumlar arası ortalama ve %95 t-güven bandı (NaN'leri yok sayar)."""
    n = np.sum(~np.isnan(matrix), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # tamamen NaN sütunlar (veri yok) beklenen durum
        mean = np.nanmean(matrix, axis=0)
        sem = np.nanstd(matrix, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if matrix.shape[0] > 1 \
            else np.zeros_like(mean)
    half = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sem
    return mean, mean - half, mean + half


def plot_regret_curves(df: pd.DataFrame, title: str = "", log_y: bool = False) -> Figure:
    """AS1: ajan başına kümülatif pişmanlık, ortalama ± %95 GA bandı."""
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    for agent, group in df.groupby("agent", sort=False):
        matrix, x = curve_matrix(group, "cum_regret")
        mean, low, high = _band(matrix)
        ax.plot(x, mean, label=str(agent), linewidth=1.4)
        ax.fill_between(x, low, high, alpha=0.2)
    ax.set(xlabel="Tur", ylabel="Kümülatif pişmanlık", title=title)
    if log_y:
        ax.set_yscale("log")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    return fig


def plot_ablation_heatmap(table: pd.DataFrame, x: str, y: str, value: str, title: str = "",
                          higher_is_better: bool = False, row_order: list | None = None) -> Figure:
    """AS2: (x × y) ısı haritası; değer = ağsıza göre göreli değişim. MAVİ = iyileşme, KIRMIZI = kötüleşme."""
    pivot = table.pivot_table(index=y, columns=x, values=value, aggfunc="mean").sort_index()
    if row_order is not None:
        pivot = pivot.reindex([r for r in row_order if r in pivot.index])
    limit = float(np.nanmax(np.abs(pivot.to_numpy()))) or 1.0
    fig = Figure(figsize=(6.5, 0.9 + 0.55 * max(pivot.shape[0], 4)))
    ax = fig.subplots()
    image = ax.imshow(pivot.to_numpy(), cmap="RdBu" if higher_is_better else "RdBu_r", vmin=-limit, vmax=limit,
                      aspect="auto")

    def tick(v: object) -> str:
        return f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v)

    ax.set_xticks(range(len(pivot.columns)), [tick(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [tick(r) for r in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            cell = pivot.iat[i, j]
            if cell != cell:
                continue
            strong = abs(cell) > 0.6 * limit
            ax.text(j, i, f"{cell:+.1%}", ha="center", va="center", fontsize=8,
                    color="white" if strong else "black")
    ax.set(xlabel=x.removeprefix("cond_"), ylabel=y, title=title)
    fig.colorbar(image, ax=ax, label=value)
    return fig


def plot_cold_start_curves(df: pd.DataFrame, title: str = "") -> Figure:
    """AS2: soğuk kullanıcının k. etkileşimdeki CTR'ı (ortalama ± GA); kesikli çizgi = sıcak kullanıcı."""
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    for agent, group in df.groupby("agent", sort=False):
        matrix, x = curve_matrix(group, "cold_ctr_curve")
        mean, low, high = _band(matrix)
        line, = ax.plot(x, mean, label=str(agent), linewidth=1.4)
        ax.fill_between(x, low, high, alpha=0.2, color=line.get_color())
        if "warm_ctr_curve" in group:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warm = np.nanmean(curve_matrix(group, "warm_ctr_curve")[0], axis=0)
            ax.plot(x, warm, "--", color=line.get_color(), linewidth=0.8)
    ax.set(xlabel="Kullanıcının k. etkileşimi", ylabel="CTR", title=title)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    return fig


def plot_bot_robustness(degradation: pd.DataFrame, title: str = "") -> Figure:
    """AS3: bot oranı × ajan için göreli bozulma; panel = (yerleşim, bot tipi)."""
    panels = degradation.groupby(["placement", "behavior"], sort=True)
    fig = Figure(figsize=(5 * max(len(panels), 1), 4))
    axes = np.atleast_1d(fig.subplots(1, max(len(panels), 1), sharey=True))
    for ax, ((placement, behavior), panel) in zip(axes, panels, strict=False):
        for agent, group in panel.groupby("agent", sort=False):
            per_ratio = group.groupby("ratio")["degradation"]
            mean = per_ratio.mean()
            sem = per_ratio.std(ddof=1).fillna(0.0) / np.sqrt(per_ratio.count())
            ax.errorbar(mean.index, mean.to_numpy(), yerr=1.96 * sem.to_numpy(), marker="o", capsize=2,
                        label=str(agent))
        ax.set(title=f"{placement} / {behavior}", xlabel="Bot oranı")
        ax.axhline(0.0, color="k", linewidth=0.6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Göreli regret artışı")
    axes[-1].legend(fontsize=7)
    fig.suptitle(title)
    return fig


def plot_ctr_diversity_pareto(df: pd.DataFrame, diversity: str = "one_minus_gini", title: str = "") -> Figure:
    """AS4: ajan başına ortalama CTR (y) – çeşitlilik (x); Pareto cephesi çizgiyle gösterilir."""
    means = df.groupby("agent")[["ctr_overall", diversity]].mean()
    points = means[[diversity, "ctr_overall"]].to_numpy()
    front = pareto_front(points)
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    ax.scatter(points[:, 0], points[:, 1], s=28)
    for name, (px, py) in zip(means.index, points, strict=True):
        ax.annotate(str(name), (px, py), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.plot(points[front, 0], points[front, 1], "r-", linewidth=1.0, label="Pareto cephesi")
    ax.set(xlabel=diversity, ylabel="CTR", title=title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig
