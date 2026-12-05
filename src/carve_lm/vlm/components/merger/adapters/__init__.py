from __future__ import annotations

from carve_lm._core.registry import AdapterRegistry

from .base import BaseMergerAdapter, MergerProjectionBundle
from .models import Qwen2_5_VLMergerAdapter, Qwen3VLMergerAdapter

MERGER_ADAPTERS: AdapterRegistry[BaseMergerAdapter] = AdapterRegistry("merger")
MERGER_ADAPTERS.register(Qwen3VLMergerAdapter())
MERGER_ADAPTERS.register(Qwen2_5_VLMergerAdapter())

register_model_adapter = MERGER_ADAPTERS.register
get_model_adapter = MERGER_ADAPTERS.get
registered_model_adapters = MERGER_ADAPTERS.registered
resolve_model_adapter = MERGER_ADAPTERS.resolve

__all__ = [
    "MERGER_ADAPTERS",
    "BaseMergerAdapter",
    "MergerProjectionBundle",
    "Qwen2_5_VLMergerAdapter",
    "Qwen3VLMergerAdapter",
    "get_model_adapter",
    "register_model_adapter",
    "registered_model_adapters",
    "resolve_model_adapter",
]
