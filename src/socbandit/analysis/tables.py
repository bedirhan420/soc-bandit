"""LaTeX / Markdown sonuç tabloları."""
from __future__ import annotations

import pandas as pd


def summary_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Ajan × koşul: ortalama ± SD [GA]; en iyi hücre kalın; Holm-düzeltmeli p ve etki büyüklüğü sütunları."""
    raise NotImplementedError


def to_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    raise NotImplementedError
