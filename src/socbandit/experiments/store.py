"""ResultStore (Repository): sonuçları üst-veri (config özeti, git sürümü, paket sürümleri) ile saklar."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx
import numpy as np
import pandas as pd
import scipy

from socbandit.experiments.loop import RunResult

_CURVE_MIN_LEN = 2000      # bundan uzun 1-B diziler seyreltilerek saklanır
_CURVE_STRIDE = 20


def slug(text: str) -> str:
    """Dosya sistemi için güvenli ad."""
    return re.sub(r"[^A-Za-z0-9_.=,+-]", "_", text)


def condition_id(assignment: dict[str, Any]) -> str:
    """{'users.homophily': 0.5, 'network.kind': 'watts_strogatz'} -> 'users.homophily=0.5,network.kind=...'."""
    if not assignment:
        return "base"
    return slug(",".join(f"{key}={value}" for key, value in assignment.items()))


def parse_condition(cid: str) -> dict[str, Any]:
    """condition_id'nin tersi (sayısal değerler float'a çevrilir)."""
    if cid == "base":
        return {}
    out: dict[str, Any] = {}
    for part in cid.split(","):
        key, _, raw = part.partition("=")
        try:
            out[key] = float(raw)
        except ValueError:
            out[key] = raw
    return out


def _downsample(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Uzun eğrileri her 20 turda bir (son nokta dahil) saklar; indeksleri ayrıca döndürür."""
    if values.ndim != 1 or values.size < _CURVE_MIN_LEN:
        return values, None
    idx = np.unique(np.append(np.arange(_CURVE_STRIDE - 1, values.size, _CURVE_STRIDE), values.size - 1))
    return values[idx], idx


def environment_info() -> dict[str, str]:
    """Yeniden üretilebilirlik için çalışma ortamı bilgisi."""
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5, check=False)
        git = done.stdout.strip() if done.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        git = "unknown"
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "networkx": networkx.__version__,
        "pandas": pd.__version__, "git_sha": git,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


class ResultStore:
    """Düzen: <root>/<deney>/<koşul_id>/<ajan_etiketi>/seed_<n>.npz ve <root>/<deney>/manifest.json.

    Yazma atomiktir (geçici dosya + os.replace): yarıda kesilen koşu bozuk dosya bırakmaz,
    bu yüzden `exists` güvenle checkpoint olarak kullanılır.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, experiment: str, condition: str, agent: str, seed: int) -> Path:
        return self.root / experiment / condition / agent / f"seed_{seed}.npz"

    def exists(self, experiment: str, condition: str, agent: str, seed: int) -> bool:
        return self._path(experiment, condition, agent, seed).exists()

    def save(self, experiment: str, condition: str, agent: str, seed: int, result: RunResult,
             extra_meta: dict[str, Any] | None = None) -> None:
        path = self._path(experiment, condition, agent, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {}
        for key, value in result.metrics.items():
            array, idx = _downsample(np.asarray(value, dtype=np.float64))
            payload[key] = array
            if idx is not None:
                payload[f"{key}__idx"] = idx
        meta = {**result.meta, **(extra_meta or {})}
        payload["__meta__"] = np.array(json.dumps(meta, default=str))
        tmp = path.with_name("tmp_" + path.name)
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)

    def prepare(self, experiment: str, fingerprint: str, info: dict[str, Any]) -> None:
        """manifest.json yazar. Aynı klasörde FARKLI yapılandırmayla sonuç karışmasını engeller."""
        folder = self.root / experiment
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint")
            if previous != fingerprint:
                raise RuntimeError(
                    f"'{experiment}' için kayıtlı sonuçlar farklı bir yapılandırmayla üretilmiş "
                    f"({previous} ≠ {fingerprint}). Yeni output_dir seçin ya da {folder} klasörünü silin."
                )
            return
        manifest.write_text(json.dumps({"fingerprint": fingerprint, **environment_info(), **info},
                                       indent=2, default=str), encoding="utf-8")

    def load_all(self, experiment: str) -> pd.DataFrame:
        """Uzun biçimli tablo: bir satır = (koşul, ajan, tohum). Skaler metrikler sütun, eğriler dizi."""
        rows: list[dict[str, Any]] = []
        for path in sorted((self.root / experiment).glob("*/*/seed_*.npz")):
            cond, agent = path.parent.parent.name, path.parent.name
            row: dict[str, Any] = {"condition": cond, "agent": agent, "seed": int(path.stem.split("_")[1])}
            row.update({f"cond_{k}": v for k, v in parse_condition(cond).items()})
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    if key == "__meta__":
                        row.update({f"meta_{k}": v for k, v in json.loads(str(data[key])).items()})
                    else:
                        arr = data[key]
                        row[key] = float(arr) if arr.ndim == 0 else arr
            rows.append(row)
        return pd.DataFrame(rows)
