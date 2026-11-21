"""ExperimentRunner (Facade): ızgarayı genişlet -> seed'ler boyunca çalıştır -> kaydet."""
from __future__ import annotations

import copy

from socbandit.config import AgentConfig, ExperimentConfig, expand_grid, set_by_path
from socbandit.experiments.loop import RunResult
from socbandit.experiments.store import ResultStore


def expand_conditions(cfg: ExperimentConfig) -> list[tuple[dict[str, object], ExperimentConfig]]:
    """env_grid'in tam faktöriyel çarpımı; her koşul için ayrı ExperimentConfig kopyası döner."""
    out = []
    for assignment in expand_grid(cfg.env_grid):
        c = copy.deepcopy(cfg)
        for dotted, value in assignment.items():
            set_by_path(c.env, dotted, value)
        c.env_grid = {}
        out.append((dict(assignment), c))
    return out


def expand_agents(agents: list[AgentConfig]) -> list[AgentConfig]:
    """Ajan başına `grid` -> her kombinasyon için ayrı AgentConfig (label'a değerler eklenir)."""
    out: list[AgentConfig] = []
    for a in agents:
        for assignment in expand_grid(a.grid):
            params = {**a.params, **assignment}
            suffix = ",".join(f"{k}={v}" for k, v in assignment.items())
            label = a.label or a.name
            out.append(AgentConfig(a.name, f"{label}[{suffix}]" if suffix else label, params))
    return out


def run_single(cfg: ExperimentConfig, agent_cfg: AgentConfig, seed: int) -> RunResult:
    """Tek koşul × tek ajan × tek tohum (paralel işçilerin çağırdığı birim)."""
    # TODO(Hafta 3): env = build_env(cfg, seed); agent = build_agent(agent_cfg); metrics = build_metrics(cfg)
    #   rng = SeedManager(seed).generator(f"agent:{agent_cfg.label or agent_cfg.name}")
    #   result = SimulationLoop(env, agent, metrics).run(rng); result.meta'ya ağ/homofili özetini ekle
    raise NotImplementedError


class ExperimentRunner:
    def __init__(self, cfg: ExperimentConfig, store: ResultStore, n_jobs: int = 1) -> None:
        self.cfg, self.store, self.n_jobs = cfg, store, n_jobs

    def run(self) -> None:
        # TODO(Hafta 3): for koşul in expand_conditions: for ajan in expand_agents: joblib.Parallel ile
        #   seed'ler üzerinde run_single; zaten kayıtlı (koşul, ajan, seed) üçlülerini ATLA (devam edilebilirlik)
        #   NOT: bots.ratio=0 iken placement/behavior farkı anlamsız -> bu koşulları tekilleştir (E3: 20 -> 17 koşul)
        raise NotImplementedError
