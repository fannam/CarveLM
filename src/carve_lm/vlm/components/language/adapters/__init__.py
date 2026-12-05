"""Language-decoder adapters for multimodal models.

Adapters for every supported decoder (LLMs and the language decoder of VLMs)
share one registry, so ``resolve_model_adapter`` works for either.
"""

from __future__ import annotations

from carve_lm._adapters import (
    AttentionHandles,
    AttentionProjectionBundle,
    BaseModelAdapter,
    DecoderModelAdapter,
    GenericDecoderModelAdapter,
    LayerHandles,
    MLPHandles,
    MLPProjectionBundle,
    Qwen2_5_VLModelAdapter,
    Qwen3VLModelAdapter,
    get_model_adapter,
    import_object,
    object_path,
    register_model_adapter,
    registered_model_adapters,
    resolve_model_adapter,
)

__all__ = [
    "AttentionHandles",
    "AttentionProjectionBundle",
    "BaseModelAdapter",
    "DecoderModelAdapter",
    "GenericDecoderModelAdapter",
    "LayerHandles",
    "MLPHandles",
    "MLPProjectionBundle",
    "Qwen2_5_VLModelAdapter",
    "Qwen3VLModelAdapter",
    "get_model_adapter",
    "import_object",
    "object_path",
    "register_model_adapter",
    "registered_model_adapters",
    "resolve_model_adapter",
]
