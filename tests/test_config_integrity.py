"""Her YAML'daki HER koşul ve HER ajan gerçekten kurulabilmeli (ızgara × tür uyumsuzluğu gibi hataları yakalar)."""
from helpers import CONFIGS
from socbandit.bootstrap import load_plugins
from socbandit.config import load_config
from socbandit.core.registries import AGENTS
from socbandit.experiments.compose import build_env
from socbandit.experiments.runner import dedupe_conditions, expand_agents, expand_conditions


def _runnable_configs():
    for path in sorted(CONFIGS.glob("*.yaml")):
        if path.name == "base.yaml":
            continue
        cfg = load_config(path)
        if cfg.env.track == "content":          # friend izi (e5) henüz uygulanmadı
            yield path.name, cfg


def test_every_condition_of_every_yaml_builds_an_environment():
    load_plugins()
    for name, cfg in _runnable_configs():
        for assignment, condition_cfg in dedupe_conditions(expand_conditions(cfg)):
            condition_cfg.env.network.n_users = 60          # hızlı
            env = build_env(condition_cfg, seed=0)
            assert env.horizon > 0, (name, assignment)


def test_every_agent_of_every_yaml_constructs():
    load_plugins()
    for name, cfg in _runnable_configs():
        for agent in expand_agents(cfg.agents):
            assert AGENTS.create(agent.name, **agent.params) is not None, (name, agent.label)
