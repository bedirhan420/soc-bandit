from pathlib import Path

from socbandit.config import deep_merge, expand_grid, load_config, set_by_path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_expand_grid_cartesian():
    out = expand_grid({"a": [1, 2], "b": [3, 4]})
    assert len(out) == 4 and {"a": 2, "b": 3} in out
    assert expand_grid({}) == [{}]


def test_deep_merge_does_not_mutate():
    base = {"x": {"y": 1, "z": 2}}
    merged = deep_merge(base, {"x": {"y": 9}})
    assert merged == {"x": {"y": 9, "z": 2}} and base["x"]["y"] == 1


def test_all_yaml_configs_load():
    for path in sorted(CONFIGS.glob("*.yaml")):
        if path.name == "base.yaml":
            continue
        cfg = load_config(path)
        assert cfg.agents and cfg.metrics, path.name


def test_set_by_path_on_env():
    cfg = load_config(CONFIGS / "e2_network_ablation.yaml")
    set_by_path(cfg.env, "users.homophily", 0.9)
    assert cfg.env.users.homophily == 0.9


def test_seed_count():
    assert len(load_config(CONFIGS / "e1_baselines.yaml").seeds) == 30
