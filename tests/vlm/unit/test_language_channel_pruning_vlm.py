"""Pruning the language hidden size of a VLM also trims what the vision mergers feed into it."""

from __future__ import annotations

import pytest
import torch
from tests.vlm.fixtures.hf_tiny_vlm import image_logits, tiny_qwen2_5_vl, tiny_qwen3_vl

from carve_lm.vlm.components.language.pruners import WidthChannelConfig, WidthChannelPruner, WidthPruner

FAMILIES = {"qwen2_5_vl": tiny_qwen2_5_vl, "qwen3_vl": tiny_qwen3_vl}


def _merger_outputs(model):
    visual = model.model.visual
    mergers = [visual.merger, *getattr(visual, "deepstack_merger_list", [])]
    return [merger.mlp[2] if hasattr(merger, "mlp") else merger.linear_fc2 for merger in mergers]


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_structured_channel_pruning_keeps_image_inputs_working(family, tmp_path):
    model = FAMILIES[family]()
    pruner = WidthChannelPruner(model, WidthChannelConfig(pruning_ratio=0.5))
    pruner.discover()
    keep = [f"channel.hidden{idx}" for idx in range(0, 32, 2)]
    result = pruner.apply(pruner.select_groups(keep=keep))

    kept = list(range(0, 32, 2))
    for original, pruned in zip(_merger_outputs(model), _merger_outputs(result.model), strict=True):
        torch.testing.assert_close(pruned.weight, original.weight[kept])
    assert result.model.config.vision_config.out_hidden_size == 16

    logits = image_logits(result.model)
    assert torch.isfinite(logits).all()
    replayed = WidthChannelPruner.load_pruned(pruner.save_pruned(tmp_path, result), device="cpu")
    torch.testing.assert_close(image_logits(replayed.model), logits)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_element_embedding_pruning_keeps_image_inputs_working(family):
    model = FAMILIES[family]()
    scores = torch.arange(32, dtype=torch.float32)
    pruned = WidthPruner(model, device="cpu").prune_embeddings(scores, target_embedding_size=16)
    for original, trimmed in zip(_merger_outputs(model), _merger_outputs(pruned), strict=True):
        torch.testing.assert_close(trimmed.weight, original.weight[16:])
    assert torch.isfinite(image_logits(pruned)).all()
