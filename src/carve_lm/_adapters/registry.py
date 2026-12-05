"""The decoder adapter registry shared by the LLM and VLM-language namespaces.

Multimodal adapters are registered first: they match on the
``model.model.language_model`` subtree, which plain LLMs never have. The
generic ``decoder_layout`` adapter is the fallback for any Hugging Face-style
decoder.
"""

from __future__ import annotations

from carve_lm._core.registry import AdapterRegistry

from .base import BaseModelAdapter
from .decoder import GenericDecoderModelAdapter
from .models import (
    LlamaModelAdapter,
    MistralModelAdapter,
    Qwen2_5_VLModelAdapter,
    Qwen2ModelAdapter,
    Qwen3ModelAdapter,
    Qwen3VLModelAdapter,
)

DECODER_ADAPTERS: AdapterRegistry[BaseModelAdapter] = AdapterRegistry("decoder", fallback=GenericDecoderModelAdapter())

for _adapter_cls in (
    Qwen3VLModelAdapter,
    Qwen2_5_VLModelAdapter,
    LlamaModelAdapter,
    Qwen2ModelAdapter,
    Qwen3ModelAdapter,
    MistralModelAdapter,
):
    DECODER_ADAPTERS.register(_adapter_cls())

register_model_adapter = DECODER_ADAPTERS.register
get_model_adapter = DECODER_ADAPTERS.get
registered_model_adapters = DECODER_ADAPTERS.registered
resolve_model_adapter = DECODER_ADAPTERS.resolve
