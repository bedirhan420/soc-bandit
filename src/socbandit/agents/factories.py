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
from socbandit.features.hans import HANSRepresentation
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


@AGENTS.register("hans_linucb")
def make_hans_linucb(alpha: float = 1.0, ridge_lambda: float = 1.0, shrink_strength: float = 5.0,
                     refresh_every: int = 200, min_pool: int = 20, use_neighbors: bool = True,
                     use_profile: bool = True, neighbor_weighting: str = "equal", lambda_max: float = 1.0,
                     shuffled: bool = False, shuffle_seed: int = 0, neighbor_source: str = "history",
                     obs_variance: str = "multinomial", weighter: str = "uniform",
                     weighter_params: dict[str, Any] | None = None,
                     trust_c: float | None = None) -> BanditAgent:
    """HANS-LinUCB: kullanıcı başına komşu ağırlığı λ_u veriden kestirilir (features/hans.py).

    `use_neighbors=False` aynı öz-kestirimi komşusuz kullanır (ablasyon: kazanç komşudan mı, daha iyi
    öz-kestirimden mi?). `shuffled=True` karıştırılmış graf kontrolüdür. `neighbor_source`: 'history' (v1, komşuların
    ham tıklamaları) ya da 'self' (v2, komşuların profil dahil öz-kestirimleri). `obs_variance`: 'multinomial'
    (doğrulanan sürüm) ya da 'empirical' (gözlem yayılımı veriden; arkadaş izi için, features/hans.py).
    """
    rep = HANSRepresentation(shrink_strength, refresh_every, min_pool, use_neighbors, use_profile,
                             neighbor_weighting, lambda_max, shuffled, shuffle_seed, neighbor_source,
                             obs_variance)
    return LinUCBAgent(InteractionContextBuilder(rep), alpha, ridge_lambda,
                       _weighter(weighter, weighter_params, trust_c))


@AGENTS.register("hans_gate_linucb")
def make_hans_gate_linucb(alpha: float = 1.0, ridge_lambda: float = 1.0, warmup: int = 200,
                          halflife: float = 2000.0, min_lambda: float = 0.01, shuffled: bool = False,
                          shuffle_seed: int = 0, weighter: str = "uniform",
                          weighter_params: dict[str, Any] | None = None, trust_c: float | None = None,
                          **hans_params: Any) -> BanditAgent:
    """HANS-G: komşu bilgisi yalnızca tıklamaları komşusuz bağlamdan daha iyi öngördüğü sürece (agents/hans_gate.py)."""
    from socbandit.agents.hans_gate import GatedHANSAgent

    rep = HANSRepresentation(shuffled=shuffled, shuffle_seed=shuffle_seed, **hans_params)
    return GatedHANSAgent(rep, alpha, ridge_lambda, _weighter(weighter, weighter_params, trust_c),
                          warmup, halflife, min_lambda)


@AGENTS.register("logistic_ucb")
def make_logistic_ucb(alpha: float = 1.0, learning_rate: float = 1.0, ridge_lambda: float = 1.0,
                      history_prior: float = 5.0) -> BanditAgent:
    """Ağsız LinUCB ile AYNI bağlam; ödül modeli lojistik (sigmoid tıklama altında model sapması, AS1)."""
    builder = InteractionContextBuilder(SelfRepresentation(history_prior))
    return LogisticUCBAgent(builder, alpha, learning_rate, ridge_lambda)


@AGENTS.register("gob_lin")
def make_gob_lin(alpha: float = 1.0, coupling: float = 1.0) -> BanditAgent:
    """GOB.Lin (Cesa-Bianchi vd., 2013): kullanıcı başına θ_i, (I + L) ⊗ I ile graf üzerinden bağlı. Küçük ağlar."""
    from socbandit.agents.gob import GOBLinAgent

    return GOBLinAgent(alpha=alpha, use_graph=True, coupling=coupling)


@AGENTS.register("lin_ind")
def make_lin_ind(alpha: float = 1.0) -> BanditAgent:
    """LinUCB-IND: kullanıcı başına bağımsız θ_i (GOB.Lin'in grafsız hali; makaledeki karşılaştırma)."""
    from socbandit.agents.gob import GOBLinAgent

    return GOBLinAgent(alpha=alpha, use_graph=False)


def _hans_theta(**kw: Any) -> BanditAgent:
    from socbandit.agents.hans_theta import HANSThetaAgent

    return HANSThetaAgent(**kw)


@AGENTS.register("hans_theta")
def make_hans_theta(alpha: float = 0.5, **kw: Any) -> BanditAgent:
    """HANS-θ: kullanıcı başına θ_i + uyarlamalı (empirik Bayes) komşu önseli (agents/hans_theta.py)."""
    return _hans_theta(alpha=alpha, neighbor_mode="adaptive", **kw)


@AGENTS.register("hier_lin")
def make_hier_lin(alpha: float = 0.5, **kw: Any) -> BanditAgent:
    """Hiyerarşik LinUCB: kullanıcı başına θ_i, önsel = havuzlanmış θ (graf YOK). HANS-θ'nın ağsız karşılığı."""
    return _hans_theta(alpha=alpha, neighbor_mode="none", **kw)


@AGENTS.register("graph_lin")
def make_graph_lin(alpha: float = 0.5, fixed_beta: float = 0.5, **kw: Any) -> BanditAgent:
    """Sabit ağırlıklı graf önseli: m_i = θ_pool + β·δ_N(i), β sabit (net_mean'in parametre uzayı karşılığı)."""
    return _hans_theta(alpha=alpha, neighbor_mode="fixed", fixed_beta=fixed_beta, **kw)


@AGENTS.register("nela")
def make_nela(alpha: float = 0.1, ridge_lambda: float = 1.0, lasso_scale: float = 0.02,
              refresh_every: int = 200, use_detection: bool = True) -> BanditAgent:
    """NELA (Cheng ve Maghsudi, 2025): ağlı LinUCB + lasso artıklarıyla anomali tespiti. Küçük ağlar."""
    from socbandit.agents.nela import NELAAgent

    return NELAAgent(alpha=alpha, ridge_lambda=ridge_lambda, lasso_scale=lasso_scale,
                     refresh_every=refresh_every, use_detection=use_detection)
