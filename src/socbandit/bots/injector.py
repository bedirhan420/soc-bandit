"""Bot enjeksiyonu. Null Object: ratio=0 iken hiçbir şey değiştirmez."""
from __future__ import annotations

import numpy as np

from socbandit.config import BotConfig
from socbandit.core.registries import BOT_BEHAVIORS, BOT_PLACEMENTS
from socbandit.core.types import BoolArray
from socbandit.users.population import GroundTruth, UserPopulation


class BotInjector:
    """Konfigürasyondan placement + behavior stratejilerini kurar ve popülasyona uygular."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def inject(self, population: UserPopulation, rng: np.random.Generator) -> UserPopulation:
        if self.config.ratio <= 0.0:
            return population                      # Null Object davranışı
        n = population.graph.number_of_nodes()
        n_bots = int(round(self.config.ratio * n))
        placement = BOT_PLACEMENTS.create(self.config.placement)
        behavior = BOT_BEHAVIORS.create(self.config.behavior, **self.config.params)
        ids = placement.select(population.graph, n_bots, rng)
        is_bot: BoolArray = np.zeros(n, dtype=bool)
        is_bot[ids] = True
        truth = GroundTruth(population.truth.interests, is_bot, behavior)
        return UserPopulation(population.graph, truth, population.profiles,
                              population.cold_mask, population.meta)
