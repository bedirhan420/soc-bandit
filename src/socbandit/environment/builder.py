"""EnvironmentBuilder: konfigürasyondan ortamı adım adım kurar (Builder + composition root).

Tohum akışları: network, interests, profiles, catalog, bots, arrivals, noise (agent'tan bağımsız).
"""
from __future__ import annotations

import numpy as np

from socbandit.bots.injector import BotInjector
from socbandit.config import EnvConfig
from socbandit.content.catalog import ContentCatalog, generate_catalog
from socbandit.core.interfaces import RecEnvironment
from socbandit.core.registries import CLICK_MODELS, NETWORKS
from socbandit.core.seeding import SeedManager
from socbandit.environment.content_env import ContentRecEnvironment
from socbandit.environment.noise import NoiseTape, build_arrivals
from socbandit.networks.stats import describe_graph
from socbandit.users.interests import HomophilousInterestAssigner, ProfileObserver, measure_homophily
from socbandit.users.population import GroundTruth, UserPopulation


class EnvironmentBuilder:
    def __init__(self, cfg: EnvConfig, seeds: SeedManager, rounds_per_user: int, slate_size: int) -> None:
        self.cfg, self.seeds = cfg, seeds
        self.rounds_per_user, self.slate_size = rounds_per_user, slate_size

    def build_population(self) -> UserPopulation:
        c = self.cfg
        net_params = {"n_users": c.network.n_users, **c.network.params}
        graph = NETWORKS.create(c.network.kind, **net_params).generate(self.seeds.generator("network"))
        assigner = HomophilousInterestAssigner(c.users.n_topics, c.users.homophily,
                                               c.users.smoothing_steps, c.users.concentration)
        interests = assigner.assign(graph, self.seeds.generator("interests"))
        profiles, cold = ProfileObserver(c.users.profile_noise_sd, c.users.cold_start_fraction) \
            .observe(interests, self.seeds.generator("profiles"))
        truth = GroundTruth(interests, np.zeros(graph.number_of_nodes(), dtype=bool))
        meta = {**describe_graph(graph),
                **measure_homophily(graph, interests, self.seeds.generator("homophily_probe"))}
        pop = UserPopulation(graph, truth, profiles, cold, meta)
        return BotInjector(c.bots).inject(pop, self.seeds.generator("bots"))

    def build_catalog(self) -> ContentCatalog:
        return generate_catalog(self.cfg.catalog.n_items, self.cfg.users.n_topics,
                                self.cfg.catalog.concentration, self.seeds.generator("catalog"))

    def build(self) -> RecEnvironment:
        if self.cfg.track == "friend":
            return self._build_friend()
        if self.cfg.track != "content":
            raise ValueError(f"Bilinmeyen iz: {self.cfg.track}")
        pop, catalog = self.build_population(), self.build_catalog()
        horizon = self.rounds_per_user * pop.graph.number_of_nodes()
        click = CLICK_MODELS.create(self.cfg.behavior.click_model, **self.cfg.behavior.click_params)
        noise = NoiseTape(horizon, catalog.n_items, self.seeds.generator("noise"))
        arrivals = build_arrivals(pop.truth.is_bot, horizon, self.cfg.bots.activity_multiplier,
                                  self.seeds.generator("arrivals"))
        return ContentRecEnvironment(pop, catalog, click, noise, arrivals, self.slate_size)

    def _build_friend(self) -> RecEnvironment:
        """E5: arkadaş önerisi (friend_env.py). Bot yok; içerik kataloğu yok; kol = aday kullanıcı."""
        from socbandit.core.registries import ACCEPTANCE_MODELS
        from socbandit.environment.friend_env import FriendOfFriendCandidates, FriendRecEnvironment

        if self.cfg.bots.ratio > 0:
            raise ValueError("Arkadaş önerisi izinde bot desteklenmiyor (sürüm 1)")
        pop = self.build_population()
        horizon = self.rounds_per_user * pop.graph.number_of_nodes()
        b = self.cfg.behavior
        acceptance = ACCEPTANCE_MODELS.create(b.acceptance_model, **b.acceptance_params)
        arrivals = build_arrivals(pop.truth.is_bot, horizon, 1.0, self.seeds.generator("arrivals"))
        seed_of = lambda name: int(self.seeds.generator(name).integers(2**31 - 1))  # noqa: E731
        return FriendRecEnvironment(pop, acceptance, FriendOfFriendCandidates(**b.candidate_params),
                                    self.slate_size, arrivals, seed_of("noise"), seed_of("candidates"))
