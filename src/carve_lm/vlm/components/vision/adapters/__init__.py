from __future__ import annotations

from carve_lm._core.registry import AdapterRegistry

from .base import BaseVisionAdapter, VisionAttentionProjectionBundle, VisionMLPProjectionBundle
from .models import Qwen2_5_VLVisionAdapter, Qwen3VLVisionAdapter

VISION_ADAPTERS: AdapterRegistry[BaseVisionAdapter] = AdapterRegistry("vision")
VISION_ADAPTERS.register(Qwen3VLVisionAdapter())
VISION_ADAPTERS.register(Qwen2_5_VLVisionAdapter())

register_model_adapter = VISION_ADAPTERS.register
get_model_adapter = VISION_ADAPTERS.get
registered_model_adapters = VISION_ADAPTERS.registered
resolve_model_adapter = VISION_ADAPTERS.resolve

__all__ = [
    "VISION_ADAPTERS",
    "BaseVisionAdapter",
    "Qwen2_5_VLVisionAdapter",
    "Qwen3VLVisionAdapter",
    "VisionAttentionProjectionBundle",
    "VisionMLPProjectionBundle",
    "get_model_adapter",
    "register_model_adapter",
    "registered_model_adapters",
    "resolve_model_adapter",
]
