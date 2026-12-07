"""ExperimentRunner (Facade): ızgarayı genişlet -> seed'ler boyunca çalıştır -> kaydet."""
from __future__ import annotations

import copy
import dataclasses
import time
from dataclasses import dataclass
from typing import Any

from joblib import Parallel, delayed

from socbandit.config import AgentConfig, ExperimentConfig, expand_grid, set_by_path
from socbandit.core.seeding import SeedManager
from socbandit.experiments.compose import build_agent, build_env, build_metrics
from socbandit.experiments.loop import RunResult, SimulationLoop
from socbandit.experiments.store import ResultStore, condition_id, slug

_RATIO_ZERO_IRRELEVANT = ("bots.placement", "bots.behavior")


def expand_conditions(cfg: ExperimentConfig) -> list[tuple[dict[str, Any], ExperimentConfig]]:
    """env_grid'in tam faktöriyel çarpımı; her koşul için ayrı ExperimentConfig kopyası döner."""
    out = []
    for assignment in expand_grid(cfg.env_grid):
        c = copy.deepcopy(cfg)
        for dotted, value in assignment.items():
            set_by_path(c.env, dotted, value)
        c.env_grid = {}
        out.append((dict(assignment), c))
    return out


def dedupe_conditions(
    conditions: list[tuple[dict[str, Any], ExperimentConfig]],
) -> list[tuple[dict[str, Any], ExperimentConfig]]:
    """bots.ratio=0 iken yerleşim/davranış anlamsızdır: bu koşulları tekilleştirir (E3: 20 -> 17)."""
    seen: set[tuple[tuple[str, str], ...]] = set()
    out = []
    for assignment, ccfg in conditions:
        if ccfg.env.bots.ratio <= 0.0:
            assignment = {k: v for k, v in assignment.items() if k not in _RATIO_ZERO_IRRELEVANT}
        key = tuple(sorted((k, str(v)) for k, v in assignment.items()))
        if key not in seen:
            seen.add(key)
            out.append((assignment, ccfg))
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
    env = build_env(cfg, seed)
    agent = build_agent(agent_cfg)
    metrics = build_metrics(cfg)
    label = agent_cfg.label or agent_cfg.name
    rng = SeedManager(seed).generator(f"agent:{label}")     # ajanın kendi akışı; dünya akışlarından bağımsız
    start = time.perf_counter()
    result = SimulationLoop(env, agent, metrics).run(rng)
    result.meta.update({
        "seed": seed, "agent": label, "agent_name": agent_cfg.name, "agent_params": agent_cfg.params,
        "runtime_sec": round(time.perf_counter() - start, 3), "horizon": env.horizon,
        "config_fingerprint": cfg.fingerprint(),
        **{f"world_{k}": v for k, v in env.summary().items()},
        **{f"agent_{k}": v for k, v in agent.diagnostics().items()},
    })
    flagged = getattr(agent, "flagged_users", None)             # NELA: tespit isabeti (döngü BİTTİKTEN sonra)
    bot_mask = getattr(env, "bot_mask", None)
    if callable(flagged) and callable(bot_mask):
        result.meta.update({f"agent_{k}": v for k, v in detection_scores(flagged(), bot_mask()).items()})
    return result


def detection_scores(flagged: Any, is_bot: Any) -> dict[str, float]:
    """İşaretlenen kullanıcı kümesinin gerçek botlara göre kesinlik / duyarlılık / yanlış alarm sayısı."""
    import numpy as np

    flag = np.zeros(len(is_bot), dtype=bool)
    flag[np.asarray(list(flagged), dtype=int)] = True
    bots = np.asarray(is_bot, dtype=bool)
    tp = int((flag & bots).sum())
    return {"det_flagged": float(flag.sum()), "det_true_pos": float(tp),
            "det_false_pos": float((flag & ~bots).sum()),
            "det_precision": tp / flag.sum() if flag.sum() else float("nan"),
            "det_recall": tp / bots.sum() if bots.sum() else float("nan")}


@dataclass(frozen=True)
class Job:
    experiment: str
    condition: str
    assignment: dict[str, Any]
    cfg: ExperimentConfig
    agent_cfg: AgentConfig
    seed: int

    @property
    def agent_dir(self) -> str:
        return slug(self.agent_cfg.label or self.agent_cfg.name)


def execute_job(job: Job, store: ResultStore) -> None:
    result = run_single(job.cfg, job.agent_cfg, job.seed)
    store.save(job.experiment, job.condition, job.agent_dir, job.seed, result,
               {"condition": job.assignment})


class ExperimentRunner:
    def __init__(self, cfg: ExperimentConfig, store: ResultStore, n_jobs: int = 1) -> None:
        self.cfg, self.store, self.n_jobs = cfg, store, n_jobs

    def plan(self) -> list[Job]:
        """Henüz tamamlanmamış işler (checkpoint: kayıtlı (koşul, ajan, tohum) üçlüleri atlanır)."""
        agents = expand_agents(self.cfg.agents)
        labels = [a.label or a.name for a in agents]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Ajan etiketleri benzersiz olmalı: {labels}")
        jobs: list[Job] = []
        for assignment, ccfg in dedupe_conditions(expand_conditions(self.cfg)):
            cid = condition_id(assignment)
            for agent_cfg in agents:
                for seed in self.cfg.seeds:
                    job = Job(self.cfg.name, cid, assignment, ccfg, agent_cfg, seed)
                    if not self.store.exists(job.experiment, cid, job.agent_dir, seed):
                        jobs.append(job)
        return jobs

    def run(self) -> None:
        # Tohum listesi artırılarak devam edilebilsin diye parmak izi tohumsuz hesaplanır.
        comparable = dataclasses.replace(self.cfg, seeds=[], tuning_seeds=[])
        self.store.prepare(self.cfg.name, comparable.fingerprint(),
                           {"research_question": self.cfg.research_question,
                            "config": dataclasses.asdict(self.cfg)})
        jobs = self.plan()
        print(f"[{self.cfg.name}] {len(jobs)} koşu yapılacak (n_jobs={self.n_jobs})", flush=True)
        if self.n_jobs == 1:
            for i, job in enumerate(jobs, start=1):
                execute_job(job, self.store)
                print(f"  [{i}/{len(jobs)}] {job.condition} | {job.agent_dir} | seed={job.seed}", flush=True)
        else:
            Parallel(n_jobs=self.n_jobs, verbose=5)(delayed(execute_job)(job, self.store) for job in jobs)
        print(f"[{self.cfg.name}] tamamlandı -> {self.store.root / self.cfg.name}", flush=True)
