"""Bağlantı kabul modeli (üçgen kapanması): ortak komşu ve ilgi benzerliğine bağlı."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import AcceptanceModel
from socbandit.core.registries import ACCEPTANCE_MODELS
from socbandit.core.types import FloatArray, IntArray


@ACCEPTANCE_MODELS.register("triadic")
class TriadicClosureAcceptance(AcceptanceModel):
    """p = σ(b0 + b1·log(1+ortak_komşu) + b2·benzerlik)."""

    def __init__(self, b0: float = -3.0, b_common: float = 1.0, b_sim: float = 4.0) -> None:
        self.b0, self.b_common, self.b_sim = b0, b_common, b_sim

    def prob(self, n_common_neighbors: IntArray, interest_similarity: FloatArray) -> FloatArray:
        z = self.b0 + self.b_common * np.log1p(n_common_neighbors) + self.b_sim * interest_similarity
        return 1.0 / (1.0 + np.exp(-z))
