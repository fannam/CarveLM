"""Depth pruning on real HuggingFace decoders: KV-cache indices and per-layer config must follow the kept layers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from carve_lm.llm.pruners import DepthBlockPruner, DepthLayerConfig, DepthLayerPruner

PROMPT = torch.tensor([[1, 2, 3, 4, 5, 6]])


def _tiny(model_cls, config_cls, **extra):
    torch.manual_seed(0)
    config = config_cls(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        **extra,
    )
    return model_cls(config).eval()


MODELS = {
    "llama": lambda: _tiny(LlamaForCausalLM, LlamaConfig),
    "qwen2_sliding": lambda: _tiny(
        Qwen2ForCausalLM,
        Qwen2Config,
        use_sliding_window=True,
        sliding_window=4,
        max_window_layers=2,
    ),
}


def _generate(model, use_cache: bool):
    return model.generate(
        PROMPT,
        attention_mask=torch.ones_like(PROMPT),
        max_new_tokens=4,
        do_sample=False,
        use_cache=use_cache,
    )


def _assert_consistent(pruned, kept, original_layer_types, tmp_path: Path):
    layers = pruned.model.layers
    assert [layer.self_attn.layer_idx for layer in layers] == list(range(len(kept)))
    assert pruned.config.num_hidden_layers == len(kept)
    if original_layer_types is not None:
        assert pruned.config.layer_types == [original_layer_types[idx] for idx in kept]

    torch.testing.assert_close(_generate(pruned, True), _generate(pruned, False))

    pruned.save_pretrained(tmp_path)
    reloaded = type(pruned).from_pretrained(tmp_path).eval()
    assert len(reloaded.model.layers) == len(kept)
    torch.testing.assert_close(_generate(reloaded, True), _generate(pruned, True))


@pytest.mark.parametrize("family", sorted(MODELS))
def test_depth_block_pruner_middle_block_keeps_cache_and_config_consistent(family, tmp_path):
    model = MODELS[family]()
    original_layer_types = getattr(model.config, "layer_types", None)
    pruned = DepthBlockPruner(model, device="cpu").prune([5.0, 0.0, 5.0], num_block_to_prune=1, block_size=2)
    _assert_consistent(pruned, [0, 3], original_layer_types, tmp_path)


@pytest.mark.parametrize("family", sorted(MODELS))
def test_depth_layer_pruner_importance_keeps_cache_and_config_consistent(family, tmp_path):
    model = MODELS[family]()
    original_layer_types = getattr(model.config, "layer_types", None)
    result = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=3)).run(layer_scores=[3.0, 0.0, 2.0, 1.0])
    _assert_consistent(result.model, [0, 2, 3], original_layer_types, tmp_path)


def test_qwen2_max_window_layers_is_remapped():
    model = MODELS["qwen2_sliding"]()
    pruned = DepthBlockPruner(model, device="cpu").prune([0.0, 5.0, 5.0, 5.0], num_block_to_prune=1, block_size=1)
    assert pruned.config.max_window_layers == 1
    assert pruned.config.layer_types == ["full_attention", "sliding_attention", "sliding_attention"]
