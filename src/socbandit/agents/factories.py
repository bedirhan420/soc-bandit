"""Ajan fabrikaları: YAML parametrelerinden bağımlılıkları kurup ajanı üretir (Factory Method).

Yeni ajan eklemek = buraya (veya yeni modüle) bir @AGENTS.register fonksiyonu yazmak.
Düz ajanlar (random, ucb1...) kendi modüllerinde sınıf olarak kayıtlıdır.
"""
from __future__ import annotations

from typing import Any

from socbandit.agents.linear import LinUCBAgent, LogisticUCBAgent
from socbandit.core.interfaces import BanditAgent, SampleWeighter
from socbandit.core.registries import AGENTS, REPRESENTATIONS, SMOOTHERS, WEIGHTERS
from socbandit.features.context import InteractionContextBuilder
from socbandit.features.representations import (
    NeighborAugmentedRepresentation,
    NeighborBlockRepresentation,
    SelfRepresentation,
)


def _weighter(name: str, params: dict[str, Any] | None, trust_c: float | None = None) -> SampleWeighter:
    """`trust_c` verilirse güven-ağırlıklı savunma açılır (eşik c); YAML ızgaralarında kısa yol."""
    if trust_c is not None:
        name, params = "trust_radius", {"c": trust_c}
    return WEIGHTERS.create(name, **(params or {}))


@AGENTS.register("linucb")
def make_linucb(alpha: float = 1.0, ridge_lambda: float = 1.0, weighter: str = "uniform",
                weighter_params: dict[str, Any] | None = None, history_prior: float = 5.0,
                trust_c: float | None = None) -> BanditAgent:
    """Ağ bilgisi KULLANMAYAN LinUCB (ablasyonun 'ağ yok' kolu)."""
    builder = InteractionContextBuilder(SelfRepresentation(history_prior))
    return LinUCBAgent(builder, alpha, ridge_lambda, _weighter(weighter, weighter_params, trust_c))


@AGENTS.register("net_linucb")
def make_net_linucb(alpha: float = 1.0, ridge_lambda: float = 1.0, neighbor_weight: float = 0.5,
                    smoother: str = "neighbor_mean", smoother_params: dict[str, Any] | None = None,
                    weighter: str = "uniform", weighter_params: dict[str, Any] | None = None,
                    history_prior: float = 5.0, trust_c: float | None = None) -> BanditAgent:
    """Ağ destekli LinUCB: z = (1-λ)·z_self + λ·smoother(u); λ = neighbor_weight."""
    rep = NeighborAugmentedRepresentation(
        SelfRepresentation(history_prior),
        SMOOTHERS.create(smoother, **(smoother_params or {})),
        neighbor_weight,
    )
    return LinUCBAgent(InteractionContextBuilder(rep), alpha, ridge_lambda,
                       _weighter(weighter, weighter_params, trust_c))


@AGENTS.register("block_linucb")
def make_block_linucb(alpha: float = 1.0, ridge_lambda: float = 1.0, smoother: str = "neighbor_mean",
                      smoother_params: dict[str, Any] | None = None, weighter: str = "uniform",
                      weighter_params: dict[str, Any] | None = None, history_prior: float = 5.0,
                      trust_c: float | None = None) -> BanditAgent:
    """Blok birleştirmeli LinUCB: z = [z_self ; smoother(u)], blok ağırlıklarını ridge öğrenir."""
    rep = NeighborBlockRepresentation(
        SelfRepresentation(history_prior),
        SMOOTHERS.create(smoother, **(smoother_params or {})),
    )
    return LinUCBAgent(InteractionContextBuilder(rep), alpha, ridge_lambda,
                       _weighter(weighter, weighter_params, trust_c))


@AGENTS.register("logistic_ucb")
def make_logistic_ucb(alpha: float = 1.0, learning_rate: float = 0.1) -> BanditAgent:
    builder = InteractionContextBuilder(REPRESENTATIONS.create("self"))
    return LogisticUCBAgent(builder, alpha, learning_rate)
