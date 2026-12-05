from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Simple named registry used for extensibility points (estimators, pruners, strategies)."""

    def __init__(self, name: str):
        self.name = name
        self._entries: dict[str, T] = {}

    def register(self, name: str, item: T | None = None) -> T | Callable[[T], T]:
        """Register ``item`` under ``name``; without ``item`` this returns a decorator."""
        if item is not None:
            self._register(name, item)
            return item

        def decorator(obj: T) -> T:
            self._register(name, obj)
            return obj

        return decorator

    def _register(self, name: str, item: T) -> None:
        if name in self._entries:
            raise KeyError(f"Duplicate registration for {name} in {self.name}.")
        self._entries[name] = item

    def get(self, name: str) -> T:
        try:
            return self._entries[name]
        except KeyError as exc:
            available = ", ".join(self.names()) or "<empty>"
            raise KeyError(f"Unknown {self.name} '{name}'. Available: {available}.") from exc

    def create(self, name: str, *args, **kwargs):
        """Instantiate the class registered under ``name``."""
        return self.get(name)(*args, **kwargs)

    def names(self, prefix: str | None = None) -> tuple[str, ...]:
        names = tuple(sorted(self._entries))
        if prefix is None:
            return names
        return tuple(name for name in names if name.startswith(prefix))

    def items(self) -> tuple[tuple[str, T], ...]:
        return tuple((name, self._entries[name]) for name in self.names())

    def __contains__(self, name: str) -> bool:
        return name in self._entries


class AdapterRegistry(Generic[T]):
    """Ordered registry of model adapters, resolved by ``adapter.matches(model)``.

    Adapters are tried in registration order; ``fallback`` (if any) is tried
    last and is also reachable by name.
    """

    def __init__(self, kind: str, fallback: T | None = None):
        self.kind = kind
        self._adapters: list[T] = []
        self._fallback = fallback

    def register(self, adapter: T) -> T:
        name = getattr(adapter, "name", None)
        if name is None:
            raise TypeError(f"{self.kind} adapters must define a `name` attribute.")
        if any(existing.name == name for existing in self.registered()):
            raise KeyError(f"{self.kind} adapter '{name}' is already registered.")
        self._adapters.append(adapter)
        return adapter

    def registered(self) -> tuple[T, ...]:
        fallback = (self._fallback,) if self._fallback is not None else ()
        return tuple(self._adapters) + fallback

    def get(self, name: str) -> T:
        for adapter in self.registered():
            if adapter.name == name:
                return adapter
        raise KeyError(f"Unknown {self.kind} adapter '{name}'. Available: {self._available()}.")

    def resolve(self, model, adapter: str | T | None = None) -> T:
        """Return ``adapter`` (an instance or registered name) or the first adapter matching ``model``."""
        if adapter is None:
            for candidate in self.registered():
                if candidate.matches(model):
                    return candidate
            raise TypeError(
                f"No registered {self.kind} adapter matches model type {type(model).__name__}. "
                f"Registered adapters: {self._available()}."
            )
        resolved = self.get(adapter) if isinstance(adapter, str) else adapter
        ensure_supported = getattr(resolved, "ensure_supported", None)
        if callable(ensure_supported):
            ensure_supported(model)
        return resolved

    def _available(self) -> str:
        return ", ".join(adapter.name for adapter in self.registered()) or "<empty>"
