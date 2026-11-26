"""Eklenti modüllerini içe aktararak dekoratörlerin kayıt yapmasını sağlar."""
from __future__ import annotations

import importlib

_PLUGIN_MODULES = (
    "socbandit.networks.generators",
    "socbandit.behavior.click_models",
    "socbandit.behavior.acceptance",
    "socbandit.bots.behaviors",
    "socbandit.bots.placement",
    "socbandit.features.smoothers",
    "socbandit.features.representations",
    "socbandit.features.hans",
    "socbandit.agents.weighters",
    "socbandit.agents.baselines",
    "socbandit.agents.classic",
    "socbandit.agents.linear",
    "socbandit.agents.factories",
    "socbandit.metrics.collectors",
)


def load_plugins() -> None:
    for module in _PLUGIN_MODULES:
        importlib.import_module(module)
