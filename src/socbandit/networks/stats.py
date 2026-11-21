"""Ağ betimleyici istatistikleri (rapordaki 'veri seti özeti' tablosu için)."""
from __future__ import annotations

import networkx as nx
import numpy as np


def describe_graph(graph: nx.Graph) -> dict[str, float]:
    degrees = np.array([d for _, d in graph.degree()], dtype=float)
    return {
        "n_nodes": float(graph.number_of_nodes()),
        "n_edges": float(graph.number_of_edges()),
        "mean_degree": float(degrees.mean()),
        "max_degree": float(degrees.max()),
        "density": float(nx.density(graph)),
        "avg_clustering": float(nx.average_clustering(graph)),
        "degree_assortativity": float(nx.degree_assortativity_coefficient(graph)),
    }
