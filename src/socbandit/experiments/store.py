"""ResultStore (Repository): sonuçları üst-veri (config özeti, git sürümü, paket sürümleri) ile saklar."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from socbandit.experiments.loop import RunResult


class ResultStore:
    """Düzen: <root>/<deney>/<koşul_id>/<ajan_etiketi>/seed_<n>.npz + meta.json."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def exists(self, experiment: str, condition: str, agent: str, seed: int) -> bool:
        return (self.root / experiment / condition / agent / f"seed_{seed}.npz").exists()

    def save(self, experiment: str, condition: str, agent: str, seed: int, result: RunResult,
             extra_meta: dict[str, Any] | None = None) -> None:
        raise NotImplementedError  # TODO(Hafta 3): np.savez_compressed + meta (cfg.fingerprint, git sha, versiyonlar)

    def load_all(self, experiment: str):  # type: ignore[no-untyped-def]
        """Analiz için uzun biçimli pandas.DataFrame: (koşul, ajan, seed, metrik, değer/eğri)."""
        raise NotImplementedError
