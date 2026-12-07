"""Gizli ilgi vektörleri ve homofili; gözlenebilir profil üretimi."""
from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp

from socbandit.core.types import BoolArray, FloatArray


class HomophilousInterestAssigner:
    """Yeniden-başlatmalı difüzyon: x ← (1-h)·x0 + h·P·x  (P: satır-normalize komşuluk).

    Komşular birebir aynı OLMAZ; h arttıkça komşu benzerliği artar (form gereği).
    Saf difüzyon herkesi ortak ortalamaya çeker (aşırı düzgünleşme); bu yüzden sonuçta her konu
    sütunu başlangıçtaki ortalama/std'ye yeniden ölçeklenir -> popülasyon çeşitliliği korunur.
    """

    def __init__(self, n_topics: int, homophily: float, steps: int, concentration: float) -> None:
        self.n_topics, self.homophily = n_topics, homophily
        self.steps, self.concentration = steps, concentration

    def assign(self, graph: nx.Graph, rng: np.random.Generator) -> FloatArray:
        n = graph.number_of_nodes()
        base = rng.dirichlet(np.full(self.n_topics, self.concentration), size=n)
        adj = nx.to_scipy_sparse_array(graph, nodelist=range(n), format="csr", dtype=float)
        deg = np.asarray(adj.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        transition = sp.diags(inv) @ adj
        x = base.copy()
        for _ in range(self.steps):
            x = (1 - self.homophily) * base + self.homophily * (transition @ x)
        std = np.clip(x.std(axis=0), 1e-12, None)
        x = (x - x.mean(axis=0)) / std * base.std(axis=0) + base.mean(axis=0)
        x = np.clip(x, 1e-6, None)
        return np.asarray(x / x.sum(axis=1, keepdims=True), dtype=np.float64)


def measure_homophily(graph: nx.Graph, interests: FloatArray, rng: np.random.Generator,
                      n_random_pairs: int = 5000) -> dict[str, float]:
    """Gerçekleşen homofili: komşu ve rastgele çiftlerin MERKEZLENMİŞ kosinüs benzerliği farkı.

    Merkezleme (popülasyon ortalamasını çıkarma) ortak taban benzerliğini ayıklar.
    Raporda 'ayarlanan h' yerine bu ölçülen değer de verilmelidir.
    """
    centered = interests - interests.mean(axis=0)
    unit = centered / np.clip(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12, None)
    edges = np.array(graph.edges())
    neigh = float(np.mean(np.sum(unit[edges[:, 0]] * unit[edges[:, 1]], axis=1)))
    i = rng.integers(0, len(unit), n_random_pairs)
    j = rng.integers(0, len(unit), n_random_pairs)
    rand = float(np.mean(np.sum(unit[i] * unit[j], axis=1)))
    # Klasik ölçüler (Newman 2003): baskın konuya göre kategorik asortatiflik ve konu bazında
    # kenar uçları arasındaki Pearson korelasyonunun ortalaması (sayısal asortatiflik).
    dominant = np.argmax(interests, axis=1)
    same = float(np.mean(dominant[edges[:, 0]] == dominant[edges[:, 1]]))
    share = np.bincount(dominant, minlength=interests.shape[1]) / len(dominant)
    expected = float(np.sum(share ** 2))
    topic_assort = (same - expected) / (1.0 - expected) if expected < 1.0 else 0.0
    both = np.vstack([edges, edges[:, ::-1]])                        # yönsüz: iki yön de
    a, b = interests[both[:, 0]], interests[both[:, 1]]
    corr = [np.corrcoef(a[:, t], b[:, t])[0, 1] for t in range(interests.shape[1])
            if a[:, t].std() > 1e-12 and b[:, t].std() > 1e-12]
    return {"neighbor_cos": neigh, "random_cos": rand, "gap": neigh - rand,
            "topic_assortativity": float(topic_assort), "interest_corr": float(np.mean(corr)) if corr else 0.0}


class ProfileObserver:
    """Gerçek ilgiden herkese açık profil türetir: gürültü ekler, soğuk kullanıcıları sıfırlar."""

    def __init__(self, noise_sd: float, cold_start_fraction: float) -> None:
        self.noise_sd, self.cold_start_fraction = noise_sd, cold_start_fraction

    def observe(self, interests: FloatArray, rng: np.random.Generator) -> tuple[FloatArray, BoolArray]:
        """(profiles (n,d), cold_mask (n,)). Soğuk kullanıcıda profil = düzgün dağılım (1/d)."""
        n, d = interests.shape
        noisy = interests + rng.normal(0.0, self.noise_sd, size=interests.shape)
        noisy = np.clip(noisy, 0.0, None)
        totals = noisy.sum(axis=1, keepdims=True)
        profiles = np.where(totals > 0, noisy / np.clip(totals, 1e-12, None), 1.0 / d)
        cold = np.zeros(n, dtype=bool)
        n_cold = int(round(self.cold_start_fraction * n))
        if n_cold > 0:
            cold[rng.choice(n, size=n_cold, replace=False)] = True
        profiles[cold] = 1.0 / d
        return profiles, cold
