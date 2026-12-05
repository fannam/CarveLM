"""Decoder model adapters: the contract between the shared pruning/estimation
engine and a concrete model family (LLMs and the language decoder of VLMs)."""

from __future__ import annotations

from carve_lm._core.objects import import_object, object_path

from .base import (
    AttentionHandles,
    AttentionProjectionBundle,
    BaseModelAdapter,
    LayerHandles,
    MLPHandles,
    MLPProjectionBundle,
)
from .decoder import DecoderModelAdapter, GenericDecoderModelAdapter
from .models import (
    LlamaModelAdapter,
    MistralModelAdapter,
    Qwen2_5_VLModelAdapter,
    Qwen2ModelAdapter,
    Qwen3ModelAdapter,
    Qwen3VLModelAdapter,
)
from .registry import (
    DECODER_ADAPTERS,
    get_model_adapter,
    register_model_adapter,
    registered_model_adapters,
    resolve_model_adapter,
)

__all__ = [
    "DECODER_ADAPTERS",
    "AttentionHandles",
    "AttentionProjectionBundle",
    "BaseModelAdapter",
    "DecoderModelAdapter",
    "GenericDecoderModelAdapter",
    "LayerHandles",
    "LlamaModelAdapter",
    "MLPHandles",
    "MLPProjectionBundle",
    "MistralModelAdapter",
    "Qwen2ModelAdapter",
    "Qwen2_5_VLModelAdapter",
    "Qwen3ModelAdapter",
    "Qwen3VLModelAdapter",
    "get_model_adapter",
    "import_object",
    "object_path",
    "register_model_adapter",
    "registered_model_adapters",
    "resolve_model_adapter",
]
