"""Tip güvenli deney yapılandırması + YAML yükleme + ablasyon ızgarası genişletme."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class NetworkConfig:
    kind: str = "barabasi_albert"            # barabasi_albert | watts_strogatz | snap_ego_facebook
    n_users: int = 500
    params: dict[str, Any] = field(default_factory=dict)   # türe özgü; boş = üretici varsayılanı


@dataclass
class UserConfig:
    n_topics: int = 5
    homophily: float = 0.5                   # 0 = komşular bağımsız, 1 = güçlü benzerlik
    smoothing_steps: int = 3
    concentration: float = 0.5               # Dirichlet; küçük = keskin ilgi profili
    profile_noise_sd: float = 0.3            # herkese açık profilin gürültüsü
    cold_start_fraction: float = 0.2         # profili/geçmişi boş başlayan kullanıcı oranı


@dataclass
class CatalogConfig:
    n_items: int = 50
    concentration: float = 0.2               # içerik başına baskın konu keskinliği


@dataclass
class BehaviorConfig:
    click_model: str = "sigmoid"             # sigmoid | linear
    click_params: dict[str, Any] = field(default_factory=dict)   # modele özgü; boşsa modelin (kalibre) varsayılanı
    acceptance_model: str = "triadic"        # arkadaş izi (E5): kabul modeli
    acceptance_params: dict[str, Any] = field(default_factory=dict)
    candidate_params: dict[str, Any] = field(default_factory=dict)   # FriendOfFriendCandidates


@dataclass
class BotConfig:
    ratio: float = 0.0                       # 0.05–0.30
    placement: str = "random"                # random | hub
    behavior: str = "untargeted_random"      # untargeted_random | targeted_promotion
    params: dict[str, Any] = field(default_factory=dict)
    activity_multiplier: float = 1.0         # botun gerçek kullanıcıya göre etkinlik çarpanı


@dataclass
class EnvConfig:
    track: str = "content"                   # content | friend
    network: NetworkConfig = field(default_factory=NetworkConfig)
    users: UserConfig = field(default_factory=UserConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    bots: BotConfig = field(default_factory=BotConfig)


@dataclass
class AgentConfig:
    name: str                                # AGENTS kayıt anahtarı
    label: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    grid: dict[str, list[Any]] = field(default_factory=dict)  # ajan hiperparametre ızgarası


def _seed_list(spec: Any, default: list[int]) -> list[int]:
    """{start, count} sözlüğü ya da açık liste -> tohum listesi."""
    if spec is None:
        return default
    if isinstance(spec, dict):
        return list(range(spec["start"], spec["start"] + spec["count"]))
    return [int(s) for s in spec]


@dataclass
class ExperimentConfig:
    name: str
    research_question: str = ""
    seeds: list[int] = field(default_factory=lambda: list(range(30)))
    tuning_seeds: list[int] = field(default_factory=lambda: list(range(10000, 10005)))
    rounds_per_user: int = 40
    slate_size: int = 5
    env: EnvConfig = field(default_factory=EnvConfig)
    env_grid: dict[str, list[Any]] = field(default_factory=dict)   # "users.homophily": [...]
    agents: list[AgentConfig] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    output_dir: str = "results"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExperimentConfig:
        e = d.get("env", {})
        env = EnvConfig(
            track=e.get("track", "content"),
            network=NetworkConfig(**e.get("network", {})),
            users=UserConfig(**e.get("users", {})),
            catalog=CatalogConfig(**e.get("catalog", {})),
            behavior=BehaviorConfig(**e.get("behavior", {})),
            bots=BotConfig(**e.get("bots", {})),
        )
        return cls(
            name=d["name"],
            research_question=d.get("research_question", ""),
            seeds=_seed_list(d.get("seeds"), list(range(30))),
            tuning_seeds=_seed_list(d.get("tuning_seeds"), list(range(10000, 10005))),
            rounds_per_user=d.get("rounds_per_user", 40),
            slate_size=d.get("slate_size", 5),
            env=env,
            env_grid=d.get("env_grid", {}),
            agents=[AgentConfig(**a) for a in d.get("agents", [])],
            metrics=d.get("metrics", []),
            output_dir=d.get("output_dir", "results"),
        )

    def fingerprint(self) -> str:
        """Yapılandırmanın kısa özeti; sonuç dosyalarının izlenebilirliği için."""
        blob = json.dumps(asdict(self), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_raw(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """`extends` zincirini özyinelemeli çözer (çocuk → ebeveyn → … → base); döngüye karşı korumalı."""
    resolved = path.resolve()
    if resolved in seen:
        chain = " → ".join(p.name for p in (*seen, resolved))
        raise ValueError(f"Döngüsel extends: {chain}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if parent:
        raw = deep_merge(_load_raw(path.parent / parent, (*seen, resolved)), raw)
    return raw


def load_config(path: str | Path) -> ExperimentConfig:
    """YAML'ı yükler; `extends:` zinciri varsa (ör. pilot → e2a → base) önce ataları yükleyip üzerine yazar."""
    return ExperimentConfig.from_dict(_load_raw(Path(path)))


def set_by_path(target: Any, dotted: str, value: Any) -> None:
    """`users.homophily` gibi noktalı yolla iç içe dataclass / dict alanını ayarlar."""
    *parents, leaf = dotted.split(".")
    for part in parents:
        target = target[part] if isinstance(target, dict) else getattr(target, part)
    if isinstance(target, dict):
        target[leaf] = value
    else:
        setattr(target, leaf, value)


def expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """{'a': [1,2], 'b': [3]} -> [{'a':1,'b':3}, {'a':2,'b':3}] (tam faktöriyel)."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*grid.values())]
