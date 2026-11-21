"""Hiperparametre ayarı: ADİL ve ayrık tohumlarla (test tohumlarına SIZINTI YOK)."""
from __future__ import annotations

from socbandit.config import AgentConfig, ExperimentConfig


def tune_agent(cfg: ExperimentConfig, agent: AgentConfig, tuning_seeds: list[int],
               objective: str = "cum_regret_final") -> dict[str, object]:
    """Her ajan için AYNI bütçeli (aynı ızgara boyutu, aynı tohumlar) arama; en iyi parametreyi döndür.

    Kural: tuning_seeds (10000+) ile değerlendirme tohumları (0–29) KESİŞMEZ.
    """
    raise NotImplementedError  # TODO(Hafta 3): grid'i expand_agents ile aç, ortalama hedefe göre seç
