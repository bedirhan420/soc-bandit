"""Rapor grafikleri (matplotlib). Her fonksiyon Figure döndürür; kaydetme çağıranda."""
from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure


def plot_regret_curves(df: pd.DataFrame) -> Figure:
    """AS1: ajan başına kümülatif pişmanlık ortalaması ± %95 GA bandı (log-log ek panel)."""
    raise NotImplementedError


def plot_ablation_heatmap(df: pd.DataFrame, x: str, y: str, value: str) -> Figure:
    """AS2: örn. (komşu ağırlığı × homofili) ısı haritası: ağ destekli − ağsız fark."""
    raise NotImplementedError


def plot_cold_start_curves(df: pd.DataFrame) -> Figure:
    """AS2: soğuk kullanıcı CTR öğrenme eğrisi, ağ var/yok."""
    raise NotImplementedError


def plot_bot_robustness(df: pd.DataFrame) -> Figure:
    """AS3: bot oranı × yerleşim (rastgele/hub) için göreli pişmanlık artışı; savunma dahil."""
    raise NotImplementedError


def plot_ctr_diversity_pareto(df: pd.DataFrame) -> Figure:
    """AS4: CTR (y) – 1−Gini / ILD (x) ödünleşimi; Pareto cephesi vurgulu."""
    raise NotImplementedError
