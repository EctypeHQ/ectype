"""Minimal plug-in registries.

Each extensible component kind (marginal models, joint models, metrics, enforcers, ...) has a
``Registry``. Implementations register themselves at import time with ``@REGISTRY.register``.
Registries map a stable string ``kind`` (stored in fingerprints) to a class, so loading a
fingerprint never imports arbitrary code: it can only instantiate already-registered kinds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, type[T]] = {}

    def register(self, kind: str | None = None) -> Callable[[type[T]], type[T]]:
        def deco(cls: type[T]) -> type[T]:
            key = kind or getattr(cls, "kind", None)
            if not key:
                raise ValueError(f"{cls!r} has no 'kind' to register under in {self.name}")
            if key in self._items and self._items[key] is not cls:
                raise ValueError(f"duplicate {self.name} kind {key!r}")
            self._items[key] = cls
            return cls

        return deco

    def get(self, kind: str) -> type[T]:
        try:
            return self._items[kind]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(f"unknown {self.name} kind {kind!r}; registered: {known}") from None

    def __contains__(self, kind: object) -> bool:
        return kind in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def items(self) -> list[tuple[str, type[T]]]:
        return sorted(self._items.items())
