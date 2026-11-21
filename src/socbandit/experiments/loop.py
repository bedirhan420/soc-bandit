"""Simülasyon döngüsü (Template Method): tek (ortam, ajan, tohum) çalıştırması."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from socbandit.core.interfaces import BanditAgent, Metric, RecEnvironment


@dataclass
class RunResult:
    metrics: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class SimulationLoop:
    """Sözleşme: ajan yalnızca `rewards` görür; StepInfo'nun gizli alanları yalnız metriklere gider."""

    def __init__(self, env: RecEnvironment, agent: BanditAgent, metrics: list[Metric]) -> None:
        self.env, self.agent, self.metrics = env, agent, metrics

    def run(self, agent_rng: np.random.Generator) -> RunResult:
        self.env.reset()
        self.agent.reset(agent_rng)
        for m in self.metrics:
            m.reset(self.env.horizon)
        while (obs := self.env.next_observation()) is not None:
            slate = self.agent.select(obs, self.env.slate_size)
            info = self.env.step(obs, slate)
            self.agent.update(obs, slate, info.rewards)
            for m in self.metrics:
                m.on_step(info)
        merged: dict[str, Any] = {}
        for m in self.metrics:
            merged.update(m.result())
        return RunResult(metrics=merged)
