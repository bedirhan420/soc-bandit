"""Projedeki tüm kayıt defterleri tek yerde (composition root bunları kullanır)."""
from __future__ import annotations

from socbandit.core.interfaces import (
    AcceptanceModel,
    BanditAgent,
    BotBehavior,
    BotPlacement,
    ClickModel,
    GraphSmoother,
    Metric,
    NetworkGenerator,
    SampleWeighter,
    UserRepresentation,
)
from socbandit.core.registry import Registry

AGENTS: Registry[BanditAgent] = Registry("agent")
NETWORKS: Registry[NetworkGenerator] = Registry("network")
CLICK_MODELS: Registry[ClickModel] = Registry("click_model")
ACCEPTANCE_MODELS: Registry[AcceptanceModel] = Registry("acceptance_model")
BOT_BEHAVIORS: Registry[BotBehavior] = Registry("bot_behavior")
BOT_PLACEMENTS: Registry[BotPlacement] = Registry("bot_placement")
SMOOTHERS: Registry[GraphSmoother] = Registry("smoother")
REPRESENTATIONS: Registry[UserRepresentation] = Registry("representation")
WEIGHTERS: Registry[SampleWeighter] = Registry("weighter")
METRICS: Registry[Metric] = Registry("metric")
