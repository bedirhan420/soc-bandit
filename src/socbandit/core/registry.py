"""Genel amaçlı kayıt defteri: Factory + Registry (OCP: yeni sınıf eklemek mevcut kodu değiştirmez)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Dekoratör: sınıf ya da fabrika fonksiyonunu `name` ile kaydeder."""

        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories:
                raise KeyError(f"{self._kind} '{name}' zaten kayıtlı")
            self._factories[name] = factory
            return factory

        return decorator

    def create(self, name: str, **kwargs: Any) -> T:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            raise KeyError(f"Bilinmeyen {self._kind} '{name}'. Kayıtlılar: {self.names()}") from exc
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: str) -> bool:
        return name in self._factories
