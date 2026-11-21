"""İsteğe bağlı: Gymnasium uyarlayıcısı (Adapter). `pip install -e .[gym]` gerektirir."""
from __future__ import annotations

from socbandit.core.interfaces import RecEnvironment


class GymnasiumAdapter:
    """RecEnvironment'ı gymnasium.Env arayüzüne sarar (dış RL kütüphaneleriyle deney için)."""

    def __init__(self, env: RecEnvironment) -> None:
        self._env = env

    def reset(self, *, seed: int | None = None, options: dict | None = None):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def step(self, action):  # type: ignore[no-untyped-def]
        raise NotImplementedError
