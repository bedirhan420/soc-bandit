"""İsteğe bağlı: Gymnasium uyarlayıcısı (Adapter). `pip install -e .[gym]` gerektirir."""
from __future__ import annotations

from typing import Any

from socbandit.core.interfaces import RecEnvironment


class GymnasiumAdapter:
    """RecEnvironment'ı gymnasium.Env arayüzüne sarar (dış RL kütüphaneleriyle deney için)."""

    def __init__(self, env: RecEnvironment) -> None:
        self._env = env

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        raise NotImplementedError

    def step(self, action: Any) -> Any:
        raise NotImplementedError
