"""Provider registry.

Providers register themselves at import time; the pipeline resolves them by
``capability`` (``"llm"``, ``"video"``, ...) through config. Nothing else in the
codebase imports a concrete provider, which is what keeps the backends
replaceable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TypeVar

from app.core.enums import Capability
from app.core.errors import ProviderNotFoundError

TProvider = TypeVar("TProvider")

_REGISTRY: dict[Capability, dict[str, Callable[[], TProvider]]] = {}
_INSTANCES: dict[tuple[str, str], object] = {}


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    """Discovery record for ``main.py providers``."""

    capability: str
    name: str
    factory: Callable[[], object]
    description: str = ""


def register(
    capability: Capability | str,
    name: str,
    factory: Callable[[], TProvider] | None = None,
    *,
    description: str = "",
    override: bool = False,
) -> Callable[[], TProvider] | Callable[[Callable[[], TProvider]], Callable[[], TProvider]]:
    """Register a provider factory under ``capability``/``name``.

    Two equivalent styles are supported::

        @register(Capability.LLM, "mock", description="offline")
        class MockLLMProvider(LLMProvider): ...

        @register(Capability.STORAGE, "local")
        def build_storage() -> LocalStorageProvider: ...
    """
    cap = Capability(capability)
    bucket = _REGISTRY.setdefault(cap, {})

    def add(target: Callable[[], TProvider]) -> Callable[[], TProvider]:
        if name in bucket and not override:
            raise ValueError(f"provider '{cap.value}:{name}' already registered")
        bucket[name] = target
        _PROVIDER_INFO[(cap.value, name)] = description
        return target

    if factory is None:
        return add
    return add(factory)


_PROVIDER_INFO: dict[tuple[str, str], str] = {}


def available(capability: Capability | str) -> tuple[str, ...]:
    """Names registered for a capability, sorted."""
    return tuple(sorted(_REGISTRY.get(Capability(capability), {})))


def describe(capability: Capability | str) -> tuple[ProviderInfo, ...]:
    cap = Capability(capability)
    return tuple(
        ProviderInfo(capability=cap.value, name=name, factory=factory, description=_PROVIDER_INFO.get((cap.value, name), ""))
        for name, factory in sorted(_REGISTRY.get(cap, {}).items())
    )


def get(capability: Capability | str, name: str) -> object:
    """Instantiate (and memoise) the provider registered as ``capability``/``name``."""
    cap = Capability(capability)
    cache_key = (cap.value, name)
    if cache_key in _INSTANCES:
        return _INSTANCES[cache_key]
    bucket = _REGISTRY.get(cap)
    if not bucket or name not in bucket:
        known = ", ".join(sorted(bucket)) if bucket else "none"
        raise ProviderNotFoundError(
            f"no provider '{name}' registered for capability '{cap.value}' (available: {known})"
        )
    instance = bucket[name]()
    _INSTANCES[cache_key] = instance
    return instance


def get_typed(capability: Capability | str, name: str, expected: type[TProvider]) -> TProvider:
    """Like :func:`get` but asserts the registered provider implements ``expected``."""
    instance = get(capability, name)
    if not isinstance(instance, expected):
        raise ProviderNotFoundError(
            f"provider '{capability}:{name}' is {type(instance).__name__}, expected {expected.__name__}"
        )
    return instance


def clear_instances() -> None:
    """Drop memoised instances (tests / hot provider swap)."""
    _INSTANCES.clear()


def __iter__() -> Iterator[tuple[str, tuple[str, ...]]]:
    for cap in Capability:
        yield cap.value, available(cap)