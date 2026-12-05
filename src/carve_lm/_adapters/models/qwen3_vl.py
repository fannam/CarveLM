from __future__ import annotations

import torch.nn as nn
from transformers import Qwen3VLForConditionalGeneration

from ..decoder import DecoderModelAdapter


class Qwen3VLModelAdapter(DecoderModelAdapter):
    def slice_hidden_inputs(self, model, residual_indices) -> None:
        """Vision mergers write image features into the language hidden stream."""
        from carve_lm.vlm.components.merger.adapters import resolve_model_adapter as resolve_merger_adapter
        from carve_lm.vlm.components.merger.pruners._utils import slice_merger_outputs

        slice_merger_outputs(model, resolve_merger_adapter(model, "qwen3_vl"), residual_indices)

    def __init__(self):
        super().__init__(
            name="qwen3_vl",
            model_cls=Qwen3VLForConditionalGeneration,
        )

    def matches(self, model: nn.Module) -> bool:
        if isinstance(model, Qwen3VLForConditionalGeneration):
            return True
        try:
            language_model = model.model.language_model
            layers = language_model.layers
            if len(layers) == 0:
                return False
            first_layer = layers[0]
            attention = first_layer.self_attn
            # Each access raises AttributeError when the layout does not match.
            _probe = (
                attention.q_norm,
                attention.k_norm,
                first_layer.mlp,
                first_layer.input_layernorm,
                first_layer.post_attention_layernorm,
                language_model.embed_tokens,
                language_model.norm,
                model.model.visual,
            )
        except (AttributeError, IndexError, TypeError):
            return False
        return True

    def get_layers(self, model):
        self.ensure_supported(model)
        return model.model.language_model.layers

    def set_layers(self, model, layers) -> None:
        self.ensure_supported(model)
        model.model.language_model.layers = nn.ModuleList(list(layers))

    def get_embed_tokens(self, model) -> nn.Embedding:
        self.ensure_supported(model)
        return model.model.language_model.embed_tokens

    def get_final_norm(self, model) -> nn.Module:
        self.ensure_supported(model)
        return model.model.language_model.norm

    def hidden_size(self, model) -> int:
        self.ensure_supported(model)
        text_config = getattr(model.config, "text_config", None)
        if text_config is not None and hasattr(text_config, "hidden_size"):
            return int(text_config.hidden_size)
        return int(model.model.language_model.embed_tokens.embedding_dim)

    def patch_model_hidden_size(self, model, hidden_size: int) -> None:
        self.ensure_supported(model)
        self.patch_decoder_config(model.config, "hidden_size", hidden_size)

    def patch_num_hidden_layers(self, model, num_hidden_layers: int) -> None:
        self.ensure_supported(model)
        self.patch_decoder_config(model.config, "num_hidden_layers", num_hidden_layers)
