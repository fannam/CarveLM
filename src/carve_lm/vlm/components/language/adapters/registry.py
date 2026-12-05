from __future__ import annotations

from transformers import PreTrainedModel

from .base import BaseModelAdapter
from .models import Qwen2_5_VLModelAdapter, Qwen3VLModelAdapter

_MODEL_ADAPTERS: list[BaseModelAdapter] = []


def register_model_adapter(adapter: BaseModelAdapter) -> BaseModelAdapter:
    if any(existing.name == adapter.name for existing in _MODEL_ADAPTERS):
        raise KeyError("Model adapter '{}' is already registered.".format(adapter.name))
    _MODEL_ADAPTERS.append(adapter)
    return adapter


def get_model_adapter(name: str) -> BaseModelAdapter:
    for adapter in _MODEL_ADAPTERS:
        if adapter.name == name:
            return adapter
    available = ", ".join(adapter.name for adapter in _MODEL_ADAPTERS) or "<empty>"
    raise KeyError("Unknown model adapter '{}'. Available: {}.".format(name, available))


def registered_model_adapters() -> tuple[BaseModelAdapter, ...]:
    return tuple(_MODEL_ADAPTERS)


def resolve_model_adapter(
    model: PreTrainedModel,
    adapter: str | BaseModelAdapter | None = None,
) -> BaseModelAdapter:
    if adapter is None:
        for candidate in _MODEL_ADAPTERS:
            if candidate.matches(model):
                return candidate
        available = ", ".join(candidate.name for candidate in registered_model_adapters()) or "<empty>"
        raise TypeError(
            "No registered model adapter matches model type {}. Registered adapters: {}.".format(
                type(model).__name__,
                available,
            )
        )

    resolved = get_model_adapter(adapter) if isinstance(adapter, str) else adapter
    resolved.ensure_supported(model)
    return resolved


for adapter_cls in (Qwen3VLModelAdapter, Qwen2_5_VLModelAdapter):
    register_model_adapter(adapter_cls())
