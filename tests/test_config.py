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


def test_nested_extends_inherits_from_every_ancestor(tmp_path):
    (tmp_path / "base.yaml").write_text("name: base\nmetrics: [ctr]\nslate_size: 3\n", encoding="utf-8")
    (tmp_path / "mid.yaml").write_text("extends: base.yaml\nname: mid\nagents: [{name: random}]\n", encoding="utf-8")
    (tmp_path / "leaf.yaml").write_text("extends: mid.yaml\nname: leaf\nseeds: {start: 0, count: 2}\n", encoding="utf-8")
    cfg = load_config(tmp_path / "leaf.yaml")
    assert cfg.name == "leaf" and cfg.metrics == ["ctr"] and cfg.slate_size == 3
    assert [a.name for a in cfg.agents] == ["random"] and len(cfg.seeds) == 2


def test_cyclic_extends_is_rejected(tmp_path):
    import pytest
    (tmp_path / "a.yaml").write_text("extends: b.yaml\nname: a\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\nname: b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Döngüsel"):
        load_config(tmp_path / "a.yaml")
